"""Regression and drift detection between two populations of traces.

Two questions, one engine:

* **Release comparison** — "is build B worse than build A?" Used by the CI gate
  and by post-deploy checks.
* **Continuous drift** — "has today drifted from last week?" Used by the
  scheduled monitor, where nothing was deployed but the world moved (input mix
  changed, a provider silently swapped a checkpoint, a retriever index aged).

Every metric is compared with a test appropriate to its type, corrected for
multiplicity, and reported with an effect size and a direction that knows
whether "up" is good (pass rate) or bad (latency, cost, errors).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core.model import Status, TraceSummary
from . import stats

#: metric -> (higher_is_better, kind)
METRIC_SPECS: dict[str, tuple[bool, str]] = {
    "error_rate": (False, "rate"),
    "pass_rate": (True, "rate"),
    "mean_score": (True, "continuous"),
    "duration_ms": (False, "continuous"),
    "p95_duration_ms": (False, "percentile"),
    "cost_usd": (False, "continuous"),
    "total_tokens": (False, "continuous"),
    "llm_calls": (False, "continuous"),
}


@dataclass
class MetricComparison:
    metric: str
    baseline: float
    candidate: float
    delta: float
    relative_delta: float
    p_value: float
    significant: bool
    regression: bool
    improvement: bool
    effect: float
    effect_name: str
    test: str
    n_baseline: int
    n_candidate: int
    ci_low: float | None = None
    ci_high: float | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def line(self) -> str:
        arrow = "\u2191" if self.delta > 0 else ("\u2193" if self.delta < 0 else "=")
        verdict = (
            "REGRESSION"
            if self.regression
            else ("improvement" if self.improvement else "no change")
        )
        return (
            f"{self.metric:<18} {self.baseline:>12.4g} -> {self.candidate:>12.4g} "
            f"{arrow} {self.relative_delta:+7.1%}  p={self.p_value:<8.3g} {verdict}"
        )


@dataclass
class DriftReport:
    baseline_label: str
    candidate_label: str
    comparisons: list[MetricComparison]
    warnings: list[str] = field(default_factory=list)

    @property
    def regressions(self) -> list[MetricComparison]:
        return [item for item in self.comparisons if item.regression]

    @property
    def improvements(self) -> list[MetricComparison]:
        return [item for item in self.comparisons if item.improvement]

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline_label,
            "candidate": self.candidate_label,
            "comparisons": [item.to_dict() for item in self.comparisons],
            "regressions": [item.metric for item in self.regressions],
            "improvements": [item.metric for item in self.improvements],
            "warnings": self.warnings,
        }


def _extract(traces: Sequence[TraceSummary]) -> dict[str, list[float]]:
    return {
        "duration_ms": [trace.duration_ms for trace in traces],
        "p95_duration_ms": [trace.duration_ms for trace in traces],
        "cost_usd": [trace.cost_usd for trace in traces],
        "total_tokens": [float(trace.total_tokens) for trace in traces],
        "llm_calls": [float(trace.llm_calls) for trace in traces],
        "error_rate": [1.0 if trace.status == Status.ERROR else 0.0 for trace in traces],
    }


def compare(
    baseline: Sequence[TraceSummary],
    candidate: Sequence[TraceSummary],
    *,
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
    baseline_scores: Sequence[float] | None = None,
    candidate_scores: Sequence[float] | None = None,
    min_effect: float = 0.05,
    fdr: float = 0.05,
) -> DriftReport:
    """Compare two trace populations across all standard metrics.

    ``min_effect`` is a *relative* floor: without it, a large enough sample
    makes a 0.4% latency change "significant", and a gate that fires on 0.4%
    is a gate everyone disables in week two.
    """
    warnings: list[str] = []
    if not baseline or not candidate:
        return DriftReport(baseline_label, candidate_label, [], ["empty population"])
    if min(len(baseline), len(candidate)) < 20:
        warnings.append(
            f"small samples (n={len(baseline)} vs {len(candidate)}); "
            "only large regressions are detectable"
        )

    base_values = _extract(baseline)
    cand_values = _extract(candidate)
    if baseline_scores is not None and candidate_scores is not None:
        base_values["mean_score"] = list(baseline_scores)
        cand_values["mean_score"] = list(candidate_scores)
        base_values["pass_rate"] = [1.0 if s >= 0.5 else 0.0 for s in baseline_scores]
        cand_values["pass_rate"] = [1.0 if s >= 0.5 else 0.0 for s in candidate_scores]

    raw: list[MetricComparison] = []
    for metric, values in base_values.items():
        others = cand_values.get(metric) or []
        if not values or not others:
            continue
        higher_is_better, kind = METRIC_SPECS[metric]

        if kind == "rate":
            result = stats.two_proportion_test(
                int(sum(values)), len(values), int(sum(others)), len(others)
            )
            base_stat = sum(values) / len(values)
            cand_stat = sum(others) / len(others)
        elif kind == "percentile":
            result = stats.bootstrap_diff(values, others, statistic="p95")
            base_stat = stats.percentile(values, 95)
            cand_stat = stats.percentile(others, 95)
        else:
            result = stats.mann_whitney_u(values, others)
            base_stat = stats.mean(values)
            cand_stat = stats.mean(others)

        delta = cand_stat - base_stat
        relative = delta / base_stat if base_stat else (0.0 if delta == 0 else 1.0)
        worse = (delta < 0) if higher_is_better else (delta > 0)
        material = abs(relative) >= min_effect

        raw.append(
            MetricComparison(
                metric=metric,
                baseline=base_stat,
                candidate=cand_stat,
                delta=delta,
                relative_delta=relative,
                p_value=result.p_value,
                significant=False,
                regression=False,
                improvement=False,
                effect=result.effect,
                effect_name=result.effect_name,
                test=result.test,
                n_baseline=len(values),
                n_candidate=len(others),
                ci_low=result.ci_low,
                ci_high=result.ci_high,
                note=result.note if material else "below minimum effect threshold",
            )
        )

    keep = stats.benjamini_hochberg([item.p_value for item in raw], fdr=fdr)
    for comparison, significant in zip(raw, keep):
        higher_is_better, _ = METRIC_SPECS[comparison.metric]
        material = abs(comparison.relative_delta) >= min_effect
        comparison.significant = bool(significant)
        worse = comparison.delta < 0 if higher_is_better else comparison.delta > 0
        comparison.regression = bool(significant and material and worse)
        comparison.improvement = bool(significant and material and not worse)

    raw.sort(key=lambda item: (not item.regression, item.p_value))
    return DriftReport(baseline_label, candidate_label, raw, warnings)


def input_drift(
    baseline: Sequence[TraceSummary], candidate: Sequence[TraceSummary]
) -> dict[str, Any]:
    """Detect whether the *inputs* changed, not just the outputs.

    Half of all "the model got worse" incidents are really "the traffic
    changed". PSI over token counts and a categorical shift score over
    dimensions separate the two before anyone blames the model.
    """
    psi_tokens = stats.population_stability_index(
        [float(trace.input_tokens) for trace in baseline],
        [float(trace.input_tokens) for trace in candidate],
    )
    psi_shape = stats.population_stability_index(
        [float(trace.span_count) for trace in baseline],
        [float(trace.span_count) for trace in candidate],
    )

    def distribution(traces: Sequence[TraceSummary], key: str) -> dict[str, float]:
        counts: dict[str, int] = {}
        for trace in traces:
            value = str((trace.dimensions or {}).get(key, "∅"))
            counts[value] = counts.get(value, 0) + 1
        total = sum(counts.values()) or 1
        return {value: count / total for value, count in counts.items()}

    categorical: dict[str, float] = {}
    keys = {key for trace in list(baseline) + list(candidate) for key in (trace.dimensions or {})}
    for key in keys:
        base_dist = distribution(baseline, key)
        cand_dist = distribution(candidate, key)
        # Total variation distance: interpretable as "share of traffic that
        # moved between categories".
        tvd = 0.5 * sum(
            abs(cand_dist.get(value, 0.0) - base_dist.get(value, 0.0))
            for value in set(base_dist) | set(cand_dist)
        )
        if tvd > 0.05:
            categorical[key] = round(tvd, 4)

    def label(psi: float) -> str:
        if psi < 0.1:
            return "stable"
        if psi < 0.25:
            return "moderate shift"
        return "material shift"

    return {
        "psi_input_tokens": round(psi_tokens, 4),
        "psi_input_tokens_label": label(psi_tokens),
        "psi_trace_shape": round(psi_shape, 4),
        "psi_trace_shape_label": label(psi_shape),
        "categorical_shift": dict(
            sorted(categorical.items(), key=lambda item: item[1], reverse=True)[:10]
        ),
        "verdict": _input_verdict(psi_tokens, psi_shape, categorical),
    }


def _input_verdict(psi_tokens: float, psi_shape: float, categorical: dict[str, float]) -> str:
    """Say *what* moved, not just that something did.

    A verdict of "inputs changed materially" next to two stable PSI numbers
    reads like a bug and gets the whole report ignored, so the driver is
    named explicitly.
    """
    drivers: list[str] = []
    if psi_tokens >= 0.25:
        drivers.append(f"input token distribution (PSI {psi_tokens:.2f})")
    if psi_shape >= 0.25:
        drivers.append(f"trace shape (PSI {psi_shape:.2f})")
    for key, tvd in categorical.items():
        if tvd > 0.25:
            drivers.append(f"{key} ({tvd:.0%} of traffic moved between values)")
    if not drivers:
        return "inputs look comparable; a metric change here is about the system, not the traffic"
    return (
        "inputs changed: "
        + "; ".join(drivers[:3])
        + " — rule the traffic change out before blaming the model"
    )


def change_points(
    traces: Sequence[TraceSummary], metric: str = "duration_ms", bucket_s: int = 3600
) -> list[dict[str, Any]]:
    """Bucket a metric over time and flag CUSUM change points."""
    if not traces:
        return []
    ordered = sorted(traces, key=lambda trace: trace.start_time)
    buckets: dict[int, list[float]] = {}
    for trace in ordered:
        key = int(trace.start_time // bucket_s) * bucket_s
        value = {
            "duration_ms": trace.duration_ms,
            "cost_usd": trace.cost_usd,
            "error_rate": 1.0 if trace.status == Status.ERROR else 0.0,
            "total_tokens": float(trace.total_tokens),
        }.get(metric, trace.duration_ms)
        buckets.setdefault(key, []).append(value)

    timeline = sorted(buckets.items())
    series = [stats.mean(values) for _, values in timeline]
    flagged = set(stats.cusum(series))
    return [
        {
            "bucket_start": bucket,
            "value": round(value, 4),
            "n": len(buckets[bucket]),
            "change_point": index in flagged,
        }
        for index, ((bucket, _), value) in enumerate(zip(timeline, series))
    ]
