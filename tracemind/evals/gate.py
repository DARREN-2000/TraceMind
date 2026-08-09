"""The CI regression gate.

This is TraceMind's opinionated answer to "how do you stop shipping a worse
prompt?". A gate run compares a candidate run against a baseline run and exits
non-zero only when there is *statistical evidence* of a *material* regression.

The three rules that make a gate survive contact with a real team:

1. **No flaky failures.** Significance plus a minimum effect size, with FDR
   correction across metrics. A gate that fires on noise gets bypassed.
2. **Refuse to guess.** If the datasets differ or the sample is too small to
   detect the regression the team cares about, the gate says so explicitly
   instead of returning a false green.
3. **Explain, don't just fail.** Every failure ships with the root-cause
   ranking for the newly failing cases, and a Markdown report suitable for a
   PR comment.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ..analysis import drift, rootcause, stats
from ..store.store import TraceStore


@dataclass
class GatePolicy:
    """Thresholds for a pass/fail verdict."""

    max_pass_rate_drop: float = 0.03
    max_mean_score_drop: float = 0.02
    max_p95_latency_increase: float = 0.25
    max_cost_increase: float = 0.20
    max_error_rate_increase: float = 0.02
    min_effect: float = 0.05
    fdr: float = 0.05
    require_same_dataset: bool = True
    min_cases: int = 20

    @classmethod
    def strict(cls) -> GatePolicy:
        return cls(
            max_pass_rate_drop=0.0,
            max_mean_score_drop=0.0,
            max_p95_latency_increase=0.10,
            max_cost_increase=0.05,
            max_error_rate_increase=0.0,
        )

    @classmethod
    def from_file(cls, path: str) -> GatePolicy:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in payload.items() if k in known})


@dataclass
class GateVerdict:
    passed: bool
    reasons: list[str]
    metrics: dict[str, Any]
    drift_report: drift.DriftReport | None = None
    root_cause: rootcause.RootCauseReport | None = None
    warnings: list[str] = field(default_factory=list)
    baseline_run: str = ""
    candidate_run: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "baseline_run": self.baseline_run,
            "candidate_run": self.candidate_run,
            "reasons": self.reasons,
            "metrics": self.metrics,
            "warnings": self.warnings,
            "drift": self.drift_report.to_dict() if self.drift_report else None,
            "root_cause": self.root_cause.to_dict() if self.root_cause else None,
        }

    def markdown(self) -> str:
        """PR-comment-ready report."""
        status = "✅ **TraceMind gate passed**" if self.passed else "❌ **TraceMind gate failed**"
        lines = [
            "## TraceMind regression gate",
            "",
            status,
            "",
            f"`{self.baseline_run}` → `{self.candidate_run}`",
            "",
        ]
        if self.reasons:
            lines.append("### Blocking findings")
            lines.extend(f"- {reason}" for reason in self.reasons)
            lines.append("")
        if self.drift_report and self.drift_report.comparisons:
            lines.append("### Metrics")
            lines.append("| metric | baseline | candidate | change | p | verdict |")
            lines.append("|---|---:|---:|---:|---:|---|")
            for item in self.drift_report.comparisons:
                verdict = (
                    "⚠️ regression"
                    if item.regression
                    else ("✅ improvement" if item.improvement else "–")
                )
                lines.append(
                    f"| {item.metric} | {item.baseline:.4g} | {item.candidate:.4g} | "
                    f"{item.relative_delta:+.1%} | {item.p_value:.3g} | {verdict} |"
                )
            lines.append("")
        if self.root_cause and self.root_cause.hypotheses:
            lines.append("### Most likely explanation")
            for hypothesis in self.root_cause.hypotheses[:3]:
                lines.append(f"- {hypothesis.explain()}")
            lines.append("")
        if self.warnings:
            lines.append("### Caveats")
            lines.extend(f"- {warning}" for warning in self.warnings)
        return "\n".join(lines)


def _run_metrics(store: TraceStore, run_id: str) -> dict[str, Any]:
    rows = store.eval_scores(run_id)
    traces = store.query_traces(run_id=run_id, limit=100_000)
    by_case: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_case.setdefault(row["case_id"] or row["trace_id"] or "", []).append(row)
    case_scores = {
        case: stats.mean([item["score"] for item in items]) for case, items in by_case.items()
    }
    case_passed = {case: all(item["passed"] for item in items) for case, items in by_case.items()}
    return {
        "run_id": run_id,
        "traces": traces,
        "case_scores": case_scores,
        "case_passed": case_passed,
        "scores": list(case_scores.values()),
        "pass_rate": (
            sum(1 for value in case_passed.values() if value) / len(case_passed)
            if case_passed
            else 0.0
        ),
        "mean_score": stats.mean(list(case_scores.values())),
        "n": len(case_scores),
    }


def evaluate(
    store: TraceStore,
    baseline_run: str,
    candidate_run: str,
    policy: GatePolicy | None = None,
) -> GateVerdict:
    """Compare two runs and produce a pass/fail verdict with evidence."""
    policy = policy or GatePolicy()
    warnings: list[str] = []
    reasons: list[str] = []

    base = _run_metrics(store, baseline_run)
    cand = _run_metrics(store, candidate_run)

    if not base["n"] or not cand["n"]:
        return GateVerdict(
            passed=False,
            reasons=[f"missing eval results (baseline n={base['n']}, candidate n={cand['n']})"],
            metrics={},
            baseline_run=baseline_run,
            candidate_run=candidate_run,
        )

    runs = {row["run_id"]: row for row in store.list_runs(limit=1000)}
    if policy.require_same_dataset:
        base_fp = json.loads(runs.get(baseline_run, {}).get("metadata") or "{}").get(
            "dataset_fingerprint"
        )
        cand_fp = json.loads(runs.get(candidate_run, {}).get("metadata") or "{}").get(
            "dataset_fingerprint"
        )
        if base_fp and cand_fp and base_fp != cand_fp:
            reasons.append(
                "baseline and candidate used different datasets "
                f"({base_fp} vs {cand_fp}); the comparison would be meaningless"
            )

    if min(base["n"], cand["n"]) < policy.min_cases:
        warnings.append(
            f"only {min(base['n'], cand['n'])} cases per side; "
            f"~{stats.required_sample_size(base['pass_rate'] or 0.9, policy.max_pass_rate_drop)} "
            "would be needed to reliably detect the configured pass-rate drop"
        )

    report = drift.compare(
        base["traces"],
        cand["traces"],
        baseline_label=baseline_run,
        candidate_label=candidate_run,
        baseline_scores=base["scores"],
        candidate_scores=cand["scores"],
        min_effect=policy.min_effect,
        fdr=policy.fdr,
    )
    warnings.extend(report.warnings)

    pass_drop = base["pass_rate"] - cand["pass_rate"]
    score_drop = base["mean_score"] - cand["mean_score"]
    pass_test = stats.two_proportion_test(
        int(round(base["pass_rate"] * base["n"])),
        base["n"],
        int(round(cand["pass_rate"] * cand["n"])),
        cand["n"],
    )

    if pass_drop > policy.max_pass_rate_drop and pass_test.p_value < 0.05:
        reasons.append(
            f"pass rate dropped {pass_drop:.1%} "
            f"({base['pass_rate']:.1%} → {cand['pass_rate']:.1%}, p={pass_test.p_value:.3g}), "
            f"budget is {policy.max_pass_rate_drop:.1%}"
        )
    elif pass_drop > policy.max_pass_rate_drop:
        warnings.append(
            f"pass rate dropped {pass_drop:.1%} but the change is not statistically "
            f"significant (p={pass_test.p_value:.3g}) — not blocking"
        )

    if score_drop > policy.max_mean_score_drop:
        score_test = stats.mann_whitney_u(base["scores"], cand["scores"])
        if score_test.p_value < 0.05:
            reasons.append(
                f"mean score dropped {score_drop:.3f} "
                f"({base['mean_score']:.3f} → {cand['mean_score']:.3f}, "
                f"p={score_test.p_value:.3g}), budget is {policy.max_mean_score_drop:.3f}"
            )

    budget_map = {
        "p95_duration_ms": policy.max_p95_latency_increase,
        "cost_usd": policy.max_cost_increase,
        "error_rate": policy.max_error_rate_increase,
    }
    for comparison in report.comparisons:
        budget = budget_map.get(comparison.metric)
        if budget is None or not comparison.regression:
            continue
        exceeded = (
            comparison.delta > budget
            if comparison.metric == "error_rate"
            else comparison.relative_delta > budget
        )
        if exceeded:
            reasons.append(
                f"{comparison.metric} regressed {comparison.relative_delta:+.1%} "
                f"(p={comparison.p_value:.3g}), budget is "
                f"{budget:+.1%}"
            )

    # Explain the newly failing cases, not all failing cases: a case that was
    # already broken before the change is not this PR's problem.
    newly_failing = {
        case
        for case, passed in cand["case_passed"].items()
        if not passed and base["case_passed"].get(case, False)
    }
    root_cause_report = None
    if newly_failing:
        affected_traces = [
            trace for trace in cand["traces"] if (trace.case_id or "") in newly_failing
        ]
        affected_ids = {trace.trace_id for trace in affected_traces}
        root_cause_report = rootcause.analyze(
            cand["traces"],
            lambda trace: trace.trace_id in affected_ids,
            outcome_name="newly failing case",
            min_support=3,
        )

    metrics = {
        "baseline": {
            "pass_rate": base["pass_rate"],
            "mean_score": base["mean_score"],
            "n": base["n"],
        },
        "candidate": {
            "pass_rate": cand["pass_rate"],
            "mean_score": cand["mean_score"],
            "n": cand["n"],
        },
        "newly_failing_cases": sorted(newly_failing),
        "newly_fixed_cases": sorted(
            case
            for case, passed in cand["case_passed"].items()
            if passed and not base["case_passed"].get(case, True)
        ),
    }

    return GateVerdict(
        passed=not reasons,
        reasons=reasons,
        metrics=metrics,
        drift_report=report,
        root_cause=root_cause_report,
        warnings=warnings,
        baseline_run=baseline_run,
        candidate_run=candidate_run,
    )
