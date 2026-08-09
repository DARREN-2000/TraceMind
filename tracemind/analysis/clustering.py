"""Failure clustering: how many *different* problems do you actually have?

An error list with 4,000 rows is not information. The question a person has at
2am is: how many distinct things are broken, which one is biggest, and is any
of it new? This module answers that by collapsing failures into signatures.

Why deterministic normalization instead of embeddings (ADR-0008):

* It runs in milliseconds with no model, no API key, no vector store and no
  network. That preserves the zero-dependency promise and keeps clustering
  usable inside CI and in air-gapped deployments.
* It is explainable and stable. The same failures always produce the same
  clusters, so a cluster id can be referenced in a ticket next week. Embedding
  clusters drift when the model version changes.
* Failure text is machine-generated. Stack traces and provider errors are
  templates with variable slots, so masking the slots recovers the template
  almost exactly. Semantic similarity solves a problem this data does not have.

The tradeoff: two failures phrased differently by two different libraries stay
separate. That is visible and correctable; a wrong merge is neither.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core.model import Status

__all__ = [
    "DEFAULT_THRESHOLD",
    "FailureCluster",
    "cluster_failures",
    "normalize_message",
    "signature_of",
]

DEFAULT_THRESHOLD = 0.55
NEW_WINDOW_S = 3600.0 * 6

# Order matters: the most specific patterns run first so a UUID inside a URL is
# not half-masked into noise.
_MASKS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I), "<uuid>"),
    (re.compile(r"https?://[^\s'\")]+"), "<url>"),
    (re.compile(r"(/[\w.\-]+){2,}"), "<path>"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?Z?\b"), "<timestamp>"),
    (re.compile(r"0x[0-9a-f]+", re.I), "<hex>"),
    (re.compile(r"\b[0-9a-f]{16,}\b", re.I), "<hex>"),
    (re.compile(r"'[^']{0,120}'"), "'<str>'"),
    (re.compile(r'"[^"]{0,120}"'), '"<str>"'),
    (re.compile(r"\b\d+(\.\d+)?\s*(ms|s|kb|mb|gb|tokens?)\b", re.I), "<n>"),
    (re.compile(r"\b\d+(\.\d+)?\b"), "<n>"),
    (re.compile(r"\s+"), " "),
)


def normalize_message(message: str | None) -> str:
    """Reduce an error message to its template.

    Takes the last line of a traceback, because that is the actual exception;
    the frames above it are the path, not the problem.
    """
    if not message:
        return ""
    text = str(message).strip()
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) > 1 and lines[0].lower().startswith("traceback"):
        text = lines[-1]
    elif lines:
        text = lines[-1] if len(lines) > 3 else " ".join(lines)
    for pattern, replacement in _MASKS:
        text = pattern.sub(replacement, text)
    return text.strip().lower()[:300]


def signature_of(span: Any) -> str:
    """Signature = where it broke, what class of failure, and the template."""
    name = getattr(span, "name", "") or ""
    error_class = getattr(span, "error_class", None) or "unknown"
    return f"{name} | {error_class} | {normalize_message(getattr(span, 'status_message', None))}"


def _label_for(span: Any) -> str:
    """Human-facing cluster label: where it broke plus what it said."""
    name = getattr(span, "name", "") or "unknown"
    message = (getattr(span, "status_message", "") or "").strip()
    if not message:
        error_class = getattr(span, "error_class", None)
        return f"{name}: {error_class}" if error_class else name
    head = message.splitlines()[0].strip()
    if len(head) > 58:
        head = head[:55].rstrip() + "..."
    return f"{name}: {head}"


def _shingles(text: str, size: int = 3) -> set:
    """Word trigrams. Order-sensitive enough to separate different templates."""
    words = text.split()
    if len(words) < size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[index : index + size]) for index in range(len(words) - size + 1)}


def _jaccard(left: set, right: set) -> float:
    if not left or not right:
        return 1.0 if left == right else 0.0
    intersection = len(left & right)
    if not intersection:
        return 0.0
    return intersection / len(left | right)


@dataclass
class FailureCluster:
    cluster_id: str
    label: str
    signature: str
    count: int = 0
    trace_ids: list = field(default_factory=list)
    spans: list = field(default_factory=list)
    error_classes: list = field(default_factory=list)
    models: list = field(default_factory=list)
    releases: list = field(default_factory=list)
    first_seen: float = 0.0
    last_seen: float = 0.0
    example_message: str = ""
    example_trace_id: str = ""
    share: float = 0.0
    cost_usd: float = 0.0
    trend: str = "steady"
    trend_detail: str = ""

    @property
    def is_new(self) -> bool:
        return self.trend == "new"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "label": self.label,
            "signature": self.signature,
            "count": self.count,
            "share": self.share,
            "cost_usd": round(self.cost_usd, 6),
            "error_classes": self.error_classes,
            "models": self.models,
            "releases": self.releases,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "trend": self.trend,
            "trend_detail": self.trend_detail,
            "is_new": self.is_new,
            "example_message": self.example_message,
            "example_trace_id": self.example_trace_id,
            # Capped: a cluster with 3,000 traces should not produce a 3,000
            # element array in every API response.
            "trace_ids": self.trace_ids[:50],
            "trace_ids_truncated": len(self.trace_ids) > 50,
        }

    def explain(self) -> str:
        banner = {
            "new": "[NEW]",
            "growing": "[GROWING]",
            "shrinking": "[fading]",
            "steady": "[steady]",
        }.get(self.trend, "[steady]")
        classes = ", ".join(self.error_classes[:3]) or "unknown"
        lines = [
            f"{banner} {self.label}: {self.count} failures "
            f"({self.share:.0%} of all failures), class={classes}, "
            f"${self.cost_usd:.4f} wasted",
            f"    {self.trend_detail}",
            f"    e.g. {self.example_message[:120]}",
        ]
        return "\n".join(lines)


def _trend_for(
    timestamps: Sequence[float],
    now: float,
    new_window_s: float,
    total_window_s: float,
) -> tuple[str, str]:
    """Classify a cluster as new / growing / shrinking / steady.

    Deliberately crude: split the window in half and compare counts. Anything
    more sophisticated on 5 data points is false precision, and the label is a
    triage hint, not a statistical claim. The change-point detector in
    ``analysis.drift`` is the tool for real trend inference.
    """
    if not timestamps:
        return "steady", "no timing information"

    count = len(timestamps)
    first = min(timestamps)
    if count < 3:
        return "steady", f"only {count} occurrence(s)"

    if now - first <= new_window_s:
        return "new", (
            f"first seen {int((now - first) / 60)} minutes ago - "
            "this problem did not exist before that"
        )

    midpoint = now - (total_window_s / 2.0)
    recent = sum(1 for value in timestamps if value >= midpoint)
    older = count - recent

    if older == 0:
        return "growing", f"all {recent} occurrences are in the recent half of the window"
    ratio = recent / older
    if ratio >= 1.5:
        return "growing", f"{older} -> {recent} occurrences between window halves ({ratio:.1f}x)"
    if ratio <= 0.67:
        return "shrinking", f"{older} -> {recent} occurrences between window halves"
    return "steady", f"{older} -> {recent} occurrences between window halves"


def _deepest_failures(spans: Iterable[Any]) -> list:
    """One failing span per trace: the deepest one.

    A failure propagates up the tree, so a single broken tool call marks its
    parent chain as failed too. Clustering all of them would count one problem
    four times and make the biggest cluster whichever trace happens to be
    deepest.
    """
    by_trace: dict[str, list] = {}
    all_spans: dict[str, dict[str, Any]] = {}
    for span in spans:
        trace_id = getattr(span, "trace_id", None)
        if trace_id is None:
            continue
        all_spans.setdefault(trace_id, {})[getattr(span, "span_id", "")] = span
        if getattr(span, "status", None) == Status.ERROR:
            by_trace.setdefault(trace_id, []).append(span)

    chosen = []
    for trace_id, failures in by_trace.items():
        lookup = all_spans.get(trace_id, {})
        failing_ids = {getattr(span, "span_id", "") for span in failures}
        # A span is "deepest" if none of its children also failed.
        parents_with_failing_children = {
            getattr(span, "parent_span_id", None)
            for span in failures
            if getattr(span, "parent_span_id", None) in failing_ids
        }
        leaves = [
            span
            for span in failures
            if getattr(span, "span_id", "") not in parents_with_failing_children
        ]
        if not leaves:
            leaves = failures
        # Prefer the one that carries an actual message.
        leaves.sort(key=lambda span: bool(getattr(span, "status_message", None)), reverse=True)
        chosen.append(leaves[0])
        del lookup
    return chosen


def cluster_failures(
    spans: Sequence[Any],
    traces: Sequence[Any] | None = None,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_size: int = 1,
    max_clusters: int = 25,
    now: float | None = None,
    new_window_s: float = NEW_WINDOW_S,
) -> dict[str, Any]:
    """Group failing spans into recurring problems.

    Greedy single-pass clustering against cluster exemplars: O(n * k) where k
    is the number of distinct problems, which is small by construction. Exact
    signature matches short-circuit the similarity check entirely, so the
    common case (the same template repeating) is a dict lookup.
    """
    failures = _deepest_failures(spans)
    cost_by_trace: dict[str, float] = {}
    if traces:
        for trace in traces:
            cost_by_trace[getattr(trace, "trace_id", "")] = getattr(trace, "cost_usd", 0.0) or 0.0

    if not failures:
        return {
            "clusters": [],
            "failures": 0,
            "distinct_problems": 0,
            "new_problems": 0,
            "window_s": 0.0,
            "summary": "no failing spans in this window",
            "_objects": [],
        }

    timestamps = [getattr(span, "start_time", 0.0) or 0.0 for span in failures]
    resolved_now = now if now is not None else max(timestamps)
    window_s = max(1.0, resolved_now - min(timestamps))

    # Exemplars are bucketed by call site (span name + error class) rather than
    # held in one flat list. Fuzzy matching across buckets is not a tunable
    # threshold problem, it is wrong: a long shared message body dominates the
    # shingle overlap and drags the short name prefix under, so "request
    # failed" in tool.search and "request failed" in llm.gpt-4o collapse into
    # one cluster. Where a failure happened is part of what the failure is.
    exemplars: dict[str, list[tuple[str, set, FailureCluster]]] = {}
    by_signature: dict[str, FailureCluster] = {}

    for span in failures:
        signature = signature_of(span)
        cluster = by_signature.get(signature)

        if cluster is None:
            shingles = _shingles(signature)
            # Only the message body varies within a bucket, so the similarity
            # score now measures what it is supposed to measure.
            bucket_key = " | ".join(signature.split(" | ")[:2])
            bucket = exemplars.setdefault(bucket_key, [])
            best: FailureCluster | None = None
            best_score = threshold
            for _, other_shingles, candidate in bucket:
                score = _jaccard(shingles, other_shingles)
                if score >= best_score:
                    best, best_score = candidate, score
            if best is None:
                cluster = FailureCluster(
                    cluster_id=hashlib.sha1(signature.encode("utf-8")).hexdigest()[:12],
                    # The span name alone is not a label: one tool can fail in
                    # several unrelated ways, and two rows both reading
                    # "tool.parse_json" force the reader to open both to tell
                    # them apart. Carry a slice of the failure template too.
                    label=_label_for(span),
                    signature=signature,
                    example_message=(getattr(span, "status_message", "") or "").strip()[:400],
                    example_trace_id=getattr(span, "trace_id", "") or "",
                    first_seen=getattr(span, "start_time", 0.0) or 0.0,
                    last_seen=getattr(span, "start_time", 0.0) or 0.0,
                )
                bucket.append((signature, shingles, cluster))
            else:
                cluster = best
            by_signature[signature] = cluster

        started = getattr(span, "start_time", 0.0) or 0.0
        cluster.count += 1
        cluster.spans.append(getattr(span, "span_id", ""))
        trace_id = getattr(span, "trace_id", "") or ""
        if trace_id and trace_id not in cluster.trace_ids:
            cluster.trace_ids.append(trace_id)
            cluster.cost_usd += cost_by_trace.get(trace_id, 0.0)
        cluster.first_seen = min(cluster.first_seen or started, started)
        cluster.last_seen = max(cluster.last_seen, started)
        for value, bucket in (
            (getattr(span, "error_class", None), cluster.error_classes),
            (getattr(span, "model", None), cluster.models),
            (getattr(span, "release", None), cluster.releases),
        ):
            if value and value not in bucket:
                bucket.append(value)

    clusters = [
        cluster
        for call_site_bucket in exemplars.values()
        for _, _, cluster in call_site_bucket
        if cluster.count >= min_size
    ]
    total = sum(cluster.count for cluster in clusters) or 1

    for cluster in clusters:
        cluster.share = cluster.count / total
        stamps = [
            getattr(span, "start_time", 0.0) or 0.0
            for span in failures
            if (getattr(span, "trace_id", "") or "") in set(cluster.trace_ids)
        ]
        cluster.trend, cluster.trend_detail = _trend_for(
            stamps, resolved_now, new_window_s, window_s
        )

    clusters.sort(key=lambda item: (item.count, item.cost_usd), reverse=True)
    clusters = clusters[:max_clusters]
    new_problems = sum(1 for cluster in clusters if cluster.is_new)

    summary = (
        f"{len(failures)} failures collapse into {len(clusters)} distinct problem(s); "
        f"{new_problems} started inside the recent window"
    )

    return {
        "clusters": [cluster.to_dict() for cluster in clusters],
        "failures": len(failures),
        "distinct_problems": len(clusters),
        "new_problems": new_problems,
        "window_s": window_s,
        "summary": summary,
        "_objects": clusters,
    }
