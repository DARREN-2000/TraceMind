"""The root-cause engine.

This is the part of TraceMind that is not a dashboard.

The question an on-call engineer actually has is *"what changed, and which
subpopulation is responsible?"* — not "what is my p95". Given an outcome
(failure, low eval score, high latency, high cost) the engine:

1. Splits traces into an outcome group and a control group.
2. Scores every candidate dimension value on how much of the outcome it
   explains, using a proper statistical test plus an effect size.
3. Controls the false discovery rate across all tested dimensions, because
   testing hundreds of segments guarantees spurious "causes".
4. Removes redundant hypotheses that are just restatements of a stronger one
   (``model=gpt-4o-mini`` and ``prompt.version=7`` shipping together), keeping
   the one with higher explanatory coverage and flagging the correlation.
5. Ranks by a blended score of effect size, coverage and confidence.

What it does *not* do is claim causality from observational data. Every result
carries ``confounded_with`` and a plain-language caveat. The engine's job is to
turn 40 minutes of manual filtering into a ranked shortlist of five hypotheses
an engineer can check in two minutes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core.model import Span, Status, TraceSummary, critical_path
from . import stats

MIN_SUPPORT = 5

# Dimensions that are *derived from the failure itself* rather than from the
# request. "tracemind.failure.span=tool.parse_json" only exists on traces that
# already failed, so testing it against the error outcome is circular: it will
# always come back at 100% with an infinite lift and it will always outrank the
# real, actionable cause. This is the single easiest way for an
# "AI root-cause" feature to look confident and say nothing. These keys are
# excluded from hypothesis testing for failure-shaped outcomes and reported
# separately in span_blame, where they are descriptive rather than causal.
OUTCOME_DERIVED_PREFIXES = ("tracemind.failure.", "tracemind.error.")

# Structural dimensions that a failure *truncates*. A trace that dies in its
# second span has a small span_count and one LLM call because it failed, not
# the other way around. Testing them against a failure outcome measures
# survivorship, not cause, and because the surviving slice is small the lift is
# spectacular — they reliably outrank the real cause. Input-shaped dimensions
# (input_tokens, top_k, model, prompt version, release) are known before the
# request runs and stay in the running.
TRUNCATION_BIASED_DIMENSIONS = frozenset(
    {
        "tracemind.shape.span_count",
        "tracemind.shape.llm_calls",
        "tracemind.shape.tools",
        "tracemind.shape.retries",
    }
)


@dataclass
class Hypothesis:
    """One candidate explanation for an outcome."""

    dimension: str
    value: str
    outcome_rate: float
    baseline_rate: float
    lift: float
    coverage: float
    support: int
    p_value: float
    q_significant: bool
    score: float
    ci_low: float = 0.0
    ci_high: float = 0.0
    confounded_with: list[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def explain(self) -> str:
        """One-line, human-readable summary for CLI and PR comments."""
        direction = "more" if self.lift >= 1 else "less"
        return (
            f"{self.dimension}={self.value}: {self.outcome_rate:.1%} vs "
            f"{self.baseline_rate:.1%} baseline ({self.lift:.2f}x {direction} likely), "
            f"covers {self.coverage:.0%} of affected traces, n={self.support}, "
            f"p={self.p_value:.2g}"
        )


@dataclass
class RootCauseReport:
    outcome: str
    total: int
    affected: int
    baseline_rate: float
    hypotheses: list[Hypothesis]
    span_blame: list[dict[str, Any]]
    tested_dimensions: int
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "total": self.total,
            "affected": self.affected,
            "baseline_rate": self.baseline_rate,
            "tested_dimensions": self.tested_dimensions,
            "hypotheses": [item.to_dict() for item in self.hypotheses],
            "span_blame": self.span_blame,
            "warnings": self.warnings,
        }

    def summary(self) -> str:
        if not self.hypotheses:
            return (
                f"No dimension explains '{self.outcome}' beyond chance "
                f"({self.affected}/{self.total} affected). "
                "The failure looks uniformly distributed — look at the span blame "
                "table or collect more traces."
            )
        lines = [
            f"{self.affected}/{self.total} traces affected "
            f"({self.baseline_rate:.1%} baseline). Ranked explanations:"
        ]
        for index, hypothesis in enumerate(self.hypotheses[:5], start=1):
            lines.append(f"  {index}. {hypothesis.explain()}")
            if hypothesis.confounded_with:
                lines.append(f"     confounded with: {', '.join(hypothesis.confounded_with)}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Outcome definitions
# --------------------------------------------------------------------------
OutcomeFn = Callable[[TraceSummary], bool]


def outcome_error(trace: TraceSummary) -> bool:
    return trace.status == Status.ERROR


def outcome_slow(threshold_ms: float) -> OutcomeFn:
    def predicate(trace: TraceSummary) -> bool:
        return trace.duration_ms >= threshold_ms

    return predicate


def outcome_expensive(threshold_usd: float) -> OutcomeFn:
    def predicate(trace: TraceSummary) -> bool:
        return trace.cost_usd >= threshold_usd

    return predicate


def outcome_from_scores(scores: dict[str, float], threshold: float = 0.5) -> OutcomeFn:
    """Outcome = "this trace scored below threshold" (quality regressions)."""

    def predicate(trace: TraceSummary) -> bool:
        score = scores.get(trace.trace_id)
        return score is not None and score < threshold

    return predicate


OUTCOMES: dict[str, Callable[..., OutcomeFn]] = {
    "error": lambda **_: outcome_error,
    "slow": lambda threshold_ms=5000.0, **_: outcome_slow(threshold_ms),
    "expensive": lambda threshold_usd=0.05, **_: outcome_expensive(threshold_usd),
}


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
def analyze(
    traces: Sequence[TraceSummary],
    outcome: OutcomeFn = outcome_error,
    *,
    outcome_name: str = "error",
    min_support: int = MIN_SUPPORT,
    max_results: int = 12,
    fdr: float = 0.05,
    spans_by_trace: dict[str, list[Span]] | None = None,
) -> RootCauseReport:
    """Rank dimension values by how well they explain ``outcome``."""
    traces = list(traces)
    total = len(traces)
    warnings: list[str] = []
    if total == 0:
        return RootCauseReport(outcome_name, 0, 0, 0.0, [], [], 0, ["no traces"])

    affected_ids = {trace.trace_id for trace in traces if outcome(trace)}
    affected = len(affected_ids)
    baseline_rate = affected / total

    if affected == 0:
        return RootCauseReport(
            outcome_name, total, 0, 0.0, [], [], 0, ["no traces match the outcome"]
        )
    if affected == total:
        warnings.append(
            "every trace matches the outcome; there is no control group to "
            "compare against, so no dimension can be distinguished"
        )
        return RootCauseReport(
            outcome_name, total, affected, 1.0, [], _span_blame(spans_by_trace or {}), 0, warnings
        )

    required = stats.required_sample_size(baseline_rate, max(0.1, baseline_rate * 0.5))
    if total < required:
        warnings.append(
            f"sample of {total} traces is below the ~{required} needed to reliably "
            "detect a 50% relative change at this base rate; treat rankings as leads"
        )

    # 1. Contingency counts per (dimension, value).
    circular = outcome_name in ("error", "failure") or outcome_name.startswith("error")
    buckets: dict[tuple[str, str], list[int]] = {}
    for trace in traces:
        is_affected = trace.trace_id in affected_ids
        for key, raw_value in (trace.dimensions or {}).items():
            value = str(raw_value)
            if value in ("", "None", "<mixed>"):
                continue
            if circular and (
                key.startswith(OUTCOME_DERIVED_PREFIXES) or key in TRUNCATION_BIASED_DIMENSIONS
            ):
                continue  # circular by construction; see the constants above
            counts = buckets.setdefault((key, value), [0, 0])
            counts[0] += 1
            counts[1] += int(is_affected)

    # 2. Test each bucket with enough support.
    candidates: list[Hypothesis] = []
    p_values: list[float] = []
    for (dimension, value), (support, hits) in buckets.items():
        if support < min_support or support == total:
            continue  # constant dimensions explain nothing
        outside_total = total - support
        outside_hits = affected - hits
        if outside_total <= 0:
            continue
        result = stats.two_proportion_test(outside_hits, outside_total, hits, support)
        in_rate = hits / support
        out_rate = outside_hits / outside_total if outside_total else 0.0
        lift = in_rate / out_rate if out_rate > 0 else (math.inf if in_rate > 0 else 0.0)
        coverage = hits / affected if affected else 0.0
        ci_low, ci_high = stats.wilson_interval(hits, support)
        candidates.append(
            Hypothesis(
                dimension=dimension,
                value=value,
                outcome_rate=in_rate,
                baseline_rate=out_rate,
                lift=(999.0 if lift == math.inf else lift),
                coverage=coverage,
                support=support,
                p_value=result.p_value,
                q_significant=False,
                score=0.0,
                ci_low=ci_low,
                ci_high=ci_high,
                note=result.note,
            )
        )
        p_values.append(result.p_value)

    if not candidates:
        return RootCauseReport(
            outcome_name,
            total,
            affected,
            baseline_rate,
            [],
            _span_blame(spans_by_trace or {}),
            0,
            warnings + [f"no dimension had at least {min_support} traces of support"],
        )

    # 3. FDR control across all tested dimensions.
    keep_mask = stats.benjamini_hochberg(p_values, fdr=fdr)
    for hypothesis, keep in zip(candidates, keep_mask):
        hypothesis.q_significant = keep

    # 4. Rank. Effect and coverage matter as much as significance: a dimension
    #    that triples the failure rate but covers 2% of failures is a footnote.
    for hypothesis in candidates:
        effect = min(hypothesis.lift, 10.0) / 10.0
        confidence = 1.0 - min(hypothesis.p_value, 1.0)
        support_weight = min(1.0, math.log10(hypothesis.support + 1) / 2.0)
        hypothesis.score = round(
            100.0
            * (
                0.40 * effect
                + 0.35 * hypothesis.coverage
                + 0.15 * confidence
                + 0.10 * support_weight
            )
            * (1.0 if hypothesis.q_significant else 0.35),
            2,
        )

    ranked = sorted(
        (h for h in candidates if h.lift > 1.0 or h.coverage > 0.5),
        key=lambda h: h.score,
        reverse=True,
    )

    # 5. Collapse confounded restatements of the same subpopulation.
    ranked = _deduplicate(ranked, buckets, traces, affected_ids)

    return RootCauseReport(
        outcome=outcome_name,
        total=total,
        affected=affected,
        baseline_rate=baseline_rate,
        hypotheses=ranked[:max_results],
        span_blame=_span_blame(spans_by_trace or {}),
        tested_dimensions=len(candidates),
        warnings=warnings,
    )


def _deduplicate(
    ranked: list[Hypothesis],
    buckets: dict[tuple[str, str], list[int]],
    traces: Sequence[TraceSummary],
    affected_ids: set[str],
) -> list[Hypothesis]:
    """Merge hypotheses whose trace sets overlap almost entirely.

    Two dimensions that always co-occur (a model change shipped together with a
    prompt change) are statistically indistinguishable. Showing both as
    independent causes is how a root-cause tool loses an engineer's trust, so
    the weaker one is folded into ``confounded_with``.
    """
    members: dict[tuple[str, str], set[str]] = {}
    for trace in traces:
        for key, raw_value in (trace.dimensions or {}).items():
            members.setdefault((key, str(raw_value)), set()).add(trace.trace_id)

    kept: list[Hypothesis] = []
    for hypothesis in ranked:
        identity = (hypothesis.dimension, hypothesis.value)
        current = members.get(identity, set())
        duplicate_of: Hypothesis | None = None
        for existing in kept:
            other = members.get((existing.dimension, existing.value), set())
            if not current or not other:
                continue
            union = len(current | other)
            jaccard = len(current & other) / union if union else 0.0
            if jaccard >= 0.85:
                duplicate_of = existing
                break
        if duplicate_of is not None:
            label = f"{hypothesis.dimension}={hypothesis.value}"
            if label not in duplicate_of.confounded_with:
                duplicate_of.confounded_with.append(label)
        else:
            kept.append(hypothesis)
    return kept


def _span_blame(spans_by_trace: dict[str, list[Span]]) -> list[dict[str, Any]]:
    """Attribute failures to the span that actually broke first.

    A parent span is almost always ``error`` too, because the exception
    propagated. Blaming the root span is useless. This walks each trace and
    credits the *deepest earliest* failing span — the origin, not the echo.
    """
    blame: dict[tuple[str, str, str], dict[str, Any]] = {}
    for spans in spans_by_trace.values():
        failing = [span for span in spans if span.failed]
        if not failing:
            continue
        by_id = {span.span_id: span for span in spans}
        origins = [
            span
            for span in failing
            if not any(child.failed for child in spans if child.parent_span_id == span.span_id)
        ]
        for span in origins or failing[:1]:
            key = (span.name, span.kind, str(span.get("tracemind.error.class") or "unknown"))
            entry = blame.setdefault(
                key,
                {
                    "span": span.name,
                    "kind": span.kind,
                    "error_class": key[2],
                    "count": 0,
                    "example_trace_id": span.trace_id,
                    "example_message": span.status_message,
                },
            )
            entry["count"] += 1
            parent = by_id.get(span.parent_span_id or "")
            entry["parent"] = parent.name if parent else None
    return sorted(blame.values(), key=lambda item: item["count"], reverse=True)[:15]


def latency_breakdown(spans: Sequence[Span]) -> dict[str, Any]:
    """Explain one slow trace: critical path plus self-time per span.

    Self time (span duration minus time spent in children) is the number that
    identifies the guilty operation; total duration just re-describes nesting.
    """
    spans = list(spans)
    if not spans:
        return {"critical_path": [], "self_time": [], "total_ms": 0.0}

    children: dict[str, list[Span]] = {}
    for span in spans:
        children.setdefault(span.parent_span_id or "", []).append(span)

    self_times = []
    for span in spans:
        own = span.duration_ms or 0.0
        child_time = sum(child.duration_ms or 0.0 for child in children.get(span.span_id, []))
        self_times.append(
            {
                "span_id": span.span_id,
                "name": span.name,
                "kind": span.kind,
                "duration_ms": round(own, 2),
                "self_ms": round(max(0.0, own - child_time), 2),
                "status": span.status,
            }
        )
    self_times.sort(key=lambda item: item["self_ms"], reverse=True)

    path = critical_path(spans)
    root_ms = max((span.duration_ms or 0.0) for span in spans)
    by_kind: dict[str, float] = {}
    for entry in self_times:
        by_kind[entry["kind"]] = by_kind.get(entry["kind"], 0.0) + entry["self_ms"]

    return {
        "total_ms": round(root_ms, 2),
        "critical_path": [
            {
                "name": span.name,
                "kind": span.kind,
                "duration_ms": round(span.duration_ms or 0.0, 2),
            }
            for span in path
        ],
        "self_time": self_times[:20],
        "by_kind_ms": {
            kind: round(value, 2)
            for kind, value in sorted(by_kind.items(), key=lambda item: item[1], reverse=True)
        },
    }


def cost_breakdown(traces: Sequence[TraceSummary], spans: Sequence[Span]) -> dict[str, Any]:
    """Where the money goes, and which traces are the outliers.

    Spend is reported per model *and* per trace percentile, because the usual
    finding is that 3% of traces (runaway agent loops) carry 40% of the bill.
    """
    from ..core import semconv as sc

    per_model: dict[str, dict[str, float]] = {}
    for span in spans:
        model = str(span.get(sc.LLM_RESPONSE_MODEL) or span.get(sc.LLM_MODEL) or "")
        if not model:
            continue
        entry = per_model.setdefault(
            model, {"calls": 0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}
        )
        entry["calls"] += 1
        entry["cost_usd"] += float(span.get(sc.COST_USD) or 0.0)
        entry["input_tokens"] += int(span.get(sc.LLM_INPUT_TOKENS) or 0)
        entry["output_tokens"] += int(span.get(sc.LLM_OUTPUT_TOKENS) or 0)

    costs = sorted((trace.cost_usd for trace in traces), reverse=True)
    total = sum(costs)
    top_share = sum(costs[: max(1, len(costs) // 33)]) / total if total else 0.0

    return {
        "total_usd": round(total, 6),
        "per_model": {
            model: {
                "calls": entry["calls"],
                "cost_usd": round(entry["cost_usd"], 6),
                "input_tokens": entry["input_tokens"],
                "output_tokens": entry["output_tokens"],
                "share": round(entry["cost_usd"] / total, 4) if total else 0.0,
            }
            for model, entry in sorted(
                per_model.items(), key=lambda item: item[1]["cost_usd"], reverse=True
            )
        },
        "trace_cost": stats.describe(costs),
        "top_3pct_share": round(top_share, 4),
        "most_expensive": [
            {
                "trace_id": trace.trace_id,
                "cost_usd": round(trace.cost_usd, 6),
                "llm_calls": trace.llm_calls,
                "root": trace.root_name,
            }
            for trace in sorted(traces, key=lambda t: t.cost_usd, reverse=True)[:10]
        ],
    }
