"""Alert rules and evaluation.

Alerting philosophy (ADR-0010):

* **Alert on user-visible harm, not on p-values.** A statistically significant
  1% latency increase is a fascinating fact and a terrible reason to wake
  someone. Rules therefore fire on absolute thresholds and on relative change
  against a baseline window, with a minimum-sample floor so a quiet Sunday
  cannot page anyone.
* **Every alert arrives with its cause.** A notification that says
  "error rate is up" costs the responder twenty minutes of dashboard
  archaeology. TraceMind already has a root-cause engine and a failure
  clusterer, so each triggered alert carries the top hypotheses and any new
  failure clusters. This is the entire reason to alert from inside the
  observability tool rather than from Prometheus.
* **Silence is a feature.** Rules have cooldowns, minimum sample sizes, and a
  "needs N traces" state that reports "too few to say anything" instead of
  guessing.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["METRICS", "Alert", "Rule", "RuleSet", "default_rules", "evaluate"]


def _rate(values: Sequence[Any], predicate: Callable[[Any], bool]) -> float:
    return (sum(1 for item in values if predicate(item)) / len(values)) if values else 0.0


# metric name -> (human label, extractor over a list of TraceSummary, unit)
def _error_rate(traces: Sequence[Any]) -> float:
    return _rate(traces, lambda trace: trace.status == "error")


def _p95_latency(traces: Sequence[Any]) -> float:
    from ..analysis.stats import percentile

    return percentile([trace.duration_ms for trace in traces], 95)


def _mean_latency(traces: Sequence[Any]) -> float:
    from ..analysis.stats import mean

    return mean([trace.duration_ms for trace in traces])


def _cost_per_trace(traces: Sequence[Any]) -> float:
    from ..analysis.stats import mean

    return mean([trace.cost_usd for trace in traces])


def _tokens_per_trace(traces: Sequence[Any]) -> float:
    from ..analysis.stats import mean

    return mean([float(trace.total_tokens) for trace in traces])


METRICS: dict[str, tuple[str, Callable[[Sequence[Any]], float], str]] = {
    "error_rate": ("error rate", _error_rate, "ratio"),
    "p95_latency_ms": ("p95 latency", _p95_latency, "ms"),
    "mean_latency_ms": ("mean latency", _mean_latency, "ms"),
    "cost_per_trace": ("cost per trace", _cost_per_trace, "usd"),
    "tokens_per_trace": ("tokens per trace", _tokens_per_trace, "tokens"),
    # Window-level metrics, computed separately because they depend on the
    # window length rather than on per-trace values.
    "cost_per_hour": ("spend per hour", lambda traces: 0.0, "usd"),
    "throughput_per_hour": ("traces per hour", lambda traces: 0.0, "traces"),
    "new_failure_cluster": ("new failure mode", lambda traces: 0.0, "clusters"),
}

_SEVERITIES = ("info", "warning", "critical")


@dataclass
class Rule:
    """One alerting rule.

    Either ``threshold`` (absolute) or ``relative_increase`` (versus the
    preceding baseline window) must be set, except for ``new_failure_cluster``
    which is inherently a change detector.
    """

    name: str
    metric: str
    threshold: float | None = None
    relative_increase: float | None = None
    comparison: str = ">"
    window_s: float = 3600.0
    baseline_window_s: float | None = None
    min_samples: int = 30
    severity: str = "warning"
    cooldown_s: float = 3600.0
    enabled: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        if self.metric not in METRICS:
            raise ValueError(
                f"rule {self.name!r}: unknown metric {self.metric!r}; "
                "known: " + ", ".join(sorted(METRICS))
            )
        if self.severity not in _SEVERITIES:
            raise ValueError(
                f"rule {self.name!r}: severity must be one of {', '.join(_SEVERITIES)}"
            )
        if self.comparison not in (">", "<", ">=", "<="):
            raise ValueError(f"rule {self.name!r}: bad comparison {self.comparison!r}")
        if (
            self.threshold is None
            and self.relative_increase is None
            and self.metric != "new_failure_cluster"
        ):
            raise ValueError(
                f"rule {self.name!r}: set threshold, relative_increase, or both - "
                "a rule with neither can never fire"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metric": self.metric,
            "threshold": self.threshold,
            "relative_increase": self.relative_increase,
            "comparison": self.comparison,
            "window_s": self.window_s,
            "baseline_window_s": self.baseline_window_s,
            "min_samples": self.min_samples,
            "severity": self.severity,
            "cooldown_s": self.cooldown_s,
            "enabled": self.enabled,
            "description": self.description,
        }


class RuleSet(list):
    """A list of rules that can be loaded from and saved to JSON."""

    @classmethod
    def from_list(cls, items: Sequence[dict]) -> RuleSet:
        return cls(Rule(**item) for item in items)

    @classmethod
    def from_file(cls, path: str) -> RuleSet:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        items = payload["rules"] if isinstance(payload, dict) else payload
        return cls.from_list(items)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"rules": [rule.to_dict() for rule in self]}, handle, indent=2)
            handle.write("\n")


@dataclass
class Alert:
    rule: str
    metric: str
    severity: str = "warning"
    triggered: bool = False
    message: str = ""
    value: float | None = None
    baseline: float | None = None
    threshold: float | None = None
    samples: int = 0
    window_s: float = 0.0
    hypotheses: list = field(default_factory=list)
    clusters: list = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "metric": self.metric,
            "severity": self.severity,
            "triggered": self.triggered,
            "message": self.message,
            "value": self.value,
            "baseline": self.baseline,
            "threshold": self.threshold,
            "samples": self.samples,
            "window_s": self.window_s,
            "hypotheses": self.hypotheses,
            "clusters": self.clusters,
            "created_at": self.created_at,
        }

    def explain(self) -> str:
        badge = {"critical": "[CRIT]", "warning": "[WARN]", "info": "[info]"}.get(
            self.severity, "[info]"
        )
        if not self.triggered:
            return f"[ ok ] {self.rule}: {self.message}"
        lines = [f"{badge} {self.rule}: {self.message}"]
        for hypothesis in self.hypotheses[:3]:
            lines.append(
                "       likely: "
                f"{hypothesis['dimension']}={hypothesis['value']} "
                f"({hypothesis['outcome_rate']:.1%} vs {hypothesis['baseline_rate']:.1%} "
                f"baseline, p={hypothesis['p_value']:.2g})"
            )
        for cluster in self.clusters[:3]:
            lines.append(f"       new failure: {cluster['label']} x{cluster['count']}")
        return "\n".join(lines)


def default_rules() -> RuleSet:
    """Sensible defaults that will not page anyone on a quiet afternoon."""
    return RuleSet(
        [
            Rule(
                name="error-rate-regression",
                metric="error_rate",
                threshold=0.05,
                relative_increase=0.5,
                severity="critical",
                min_samples=30,
                description=(
                    "Fires when the error rate is both above 5% in absolute terms "
                    "and 50% worse than the previous window. Both conditions are "
                    "required so a jump from 0.1% to 0.2% stays quiet."
                ),
            ),
            Rule(
                name="latency-regression",
                metric="p95_latency_ms",
                relative_increase=0.4,
                severity="warning",
                min_samples=30,
                description="p95 latency 40% worse than the previous window.",
            ),
            Rule(
                name="cost-spike",
                metric="cost_per_hour",
                relative_increase=1.0,
                severity="warning",
                min_samples=30,
                description=(
                    "Hourly spend doubled. Cost regressions are usually silent: "
                    "nothing errors, a retry loop or a prompt change just bills more."
                ),
            ),
            Rule(
                name="new-failure-mode",
                metric="new_failure_cluster",
                threshold=1.0,
                severity="critical",
                min_samples=1,
                description=(
                    "A failure signature appeared that was not present before. "
                    "Catches the class of breakage that does not move an aggregate."
                ),
            ),
        ]
    )


def _window_traces(store: Any, since: float, until: float | None = None) -> list:
    traces = store.query_traces(limit=50000, since=since)
    if until is None:
        return list(traces)
    return [trace for trace in traces if trace.start_time <= until]


def _measure(metric: str, traces: Sequence[Any], window_s: float) -> float:
    if metric == "cost_per_hour":
        return sum(trace.cost_usd for trace in traces) / (window_s / 3600.0)
    if metric == "throughput_per_hour":
        return len(traces) / (window_s / 3600.0)
    return METRICS[metric][1](traces)


def _explain_failures(store: Any, traces: Sequence[Any]) -> list:
    """Attach root-cause hypotheses so the alert answers 'why', not just 'what'."""
    from ..analysis import rootcause as rootcause_mod

    failed = [trace for trace in traces if trace.status == "error"]
    if len(failed) < 3 or len(traces) < 20:
        return []
    spans_by_trace = {}
    for trace in failed[:200]:
        spans_by_trace[trace.trace_id] = store.get_trace_spans(trace.trace_id)
    report = rootcause_mod.analyze(
        list(traces), spans_by_trace=spans_by_trace, min_support=3, max_results=3
    )
    return [
        {
            "dimension": hypothesis.dimension,
            "value": hypothesis.value,
            "outcome_rate": hypothesis.outcome_rate,
            "baseline_rate": hypothesis.baseline_rate,
            "p_value": hypothesis.p_value,
            "lift": hypothesis.lift,
        }
        for hypothesis in report.hypotheses[:3]
    ]


def _new_clusters(store: Any, traces: Sequence[Any], window_s: float) -> list:
    from ..analysis import clustering as clustering_mod

    failed = [trace for trace in traces if trace.status == "error"]
    if not failed:
        return []
    spans: list = []
    for trace in failed[:300]:
        spans.extend(store.get_trace_spans(trace.trace_id))
    report = clustering_mod.cluster_failures(spans, traces, new_window_s=window_s)
    return [cluster for cluster in report["clusters"] if cluster["is_new"]]


def evaluate(
    store: Any,
    rules: Sequence[Rule] | None = None,
    *,
    now: float | None = None,
) -> list:
    """Evaluate rules against a store and return one :class:`Alert` per rule.

    Non-triggering rules are returned too, with the reason they stayed quiet.
    A monitoring tool that only reports firing rules gives you no way to tell
    "healthy" from "broken collector".
    """
    now = time.time() if now is None else now
    ruleset = list(rules) if rules is not None else list(default_rules())
    alerts: list = []

    for rule in ruleset:
        if not rule.enabled:
            continue

        window_start = now - rule.window_s
        current = _window_traces(store, window_start)
        alert = Alert(
            rule=rule.name,
            metric=rule.metric,
            severity=rule.severity,
            samples=len(current),
            window_s=rule.window_s,
            threshold=rule.threshold,
        )

        if rule.metric == "new_failure_cluster":
            clusters = _new_clusters(store, current, rule.window_s)
            if not current:
                alert.message = "no traces in this window"
            elif not clusters:
                alert.message = (
                    "no failures in this window"
                    if not any(trace.status == "error" for trace in current)
                    else "no new failure signatures"
                )
            else:
                alert.triggered = True
                alert.value = float(len(clusters))
                alert.clusters = clusters
                biggest = max(clusters, key=lambda item: item["count"])
                alert.message = (
                    f"{len(clusters)} new failure mode(s); biggest is "
                    f"{biggest['label']} with {biggest['count']} occurrence(s)"
                )
                alert.hypotheses = _explain_failures(store, current)
            alerts.append(alert)
            continue

        if len(current) < rule.min_samples:
            alert.message = (
                f"{len(current)} trace(s) in the window, needs {rule.min_samples}; "
                "too few to say anything"
            )
            alerts.append(alert)
            continue

        value = _measure(rule.metric, current, rule.window_s)
        alert.value = value

        baseline_window = rule.baseline_window_s or rule.window_s
        baseline_traces = _window_traces(store, window_start - baseline_window, until=window_start)
        baseline = (
            _measure(rule.metric, baseline_traces, baseline_window)
            if len(baseline_traces) >= rule.min_samples
            else None
        )
        alert.baseline = baseline

        label, _, unit = METRICS[rule.metric]
        absolute_hit = rule.threshold is None or (
            value > rule.threshold if rule.comparison in (">", ">=") else value < rule.threshold
        )
        relative_hit = True
        change_text = ""
        if rule.relative_increase is not None:
            if baseline is None:
                relative_hit = False
                change_text = "no comparable baseline window yet"
            elif baseline <= 0:
                relative_hit = value > 0
                change_text = f"baseline was zero, now {value:.4g}"
            else:
                change = (value - baseline) / baseline
                relative_hit = change >= rule.relative_increase
                change_text = f"{baseline:.4g} -> {value:.4g} ({change:+.0%})"

        if absolute_hit and relative_hit:
            alert.triggered = True
            parts = [f"{label} is {value:.4g}"]
            if change_text:
                parts.append(change_text)
            if rule.threshold is not None:
                parts.append(f"threshold {rule.threshold:.4g}")
            parts.append(f"n={len(current)}")
            alert.message = ", ".join(parts)
            if rule.metric in ("error_rate",):
                alert.hypotheses = _explain_failures(store, current)
        else:
            reason = []
            if not absolute_hit:
                reason.append(f"{label} {value:.4g} within threshold {rule.threshold:.4g}")
            if not relative_hit:
                reason.append(change_text or "no material change")
            alert.message = "; ".join(reason)

        alerts.append(alert)

    return alerts
