"""Core data model.

These dataclasses are the contract between the SDK, the store, the analysis
engines and the HTTP API. They are deliberately plain: no third-party
validation library, no ORM, no inheritance. Everything round-trips through
``to_dict``/``from_dict`` so a span is always JSON, a JSONL file, a SQLite row
and an HTTP payload without adapters.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from . import ids


class SpanKind:
    """The unit of work a span represents.

    Kinds are a closed set on purpose: the analysis engines reason about
    ``llm`` vs ``tool`` vs ``retriever`` failure differently, and an open
    vocabulary would make cross-service comparison meaningless.
    """

    AGENT = "agent"
    CHAIN = "chain"
    LLM = "llm"
    TOOL = "tool"
    RETRIEVER = "retriever"
    EMBEDDING = "embedding"
    RERANK = "rerank"
    GUARDRAIL = "guardrail"
    EVAL = "eval"
    CUSTOM = "custom"

    ALL: tuple[str, ...] = (
        AGENT,
        CHAIN,
        LLM,
        TOOL,
        RETRIEVER,
        EMBEDDING,
        RERANK,
        GUARDRAIL,
        EVAL,
        CUSTOM,
    )


class Status:
    UNSET = "unset"
    OK = "ok"
    ERROR = "error"

    ALL: tuple[str, ...] = (UNSET, OK, ERROR)


def _now() -> float:
    return time.time()


@dataclass
class Span:
    """A single operation inside a trace."""

    name: str
    kind: str = SpanKind.CUSTOM
    trace_id: str = field(default_factory=ids.new_trace_id)
    span_id: str = field(default_factory=ids.new_span_id)
    parent_span_id: str | None = None
    start_time: float = field(default_factory=_now)
    end_time: float | None = None
    status: str = Status.UNSET
    status_message: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    service: str = "unknown-service"
    environment: str = "dev"
    release: str = "unknown"
    session_id: str | None = None
    user_id: str | None = None

    # -- derived ---------------------------------------------------------
    @property
    def duration_ms(self) -> float | None:
        if self.end_time is None:
            return None
        return max(0.0, (self.end_time - self.start_time) * 1000.0)

    @property
    def is_root(self) -> bool:
        return self.parent_span_id is None

    @property
    def failed(self) -> bool:
        return self.status == Status.ERROR

    def get(self, key: str, default: Any = None) -> Any:
        return self.attributes.get(key, default)

    def set(self, key: str, value: Any) -> Span:
        """Set an attribute. ``None`` is ignored so absent data stays absent."""
        if value is not None:
            self.attributes[key] = value
        return self

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> Span:
        self.events.append(
            {
                "name": name,
                "timestamp": _now(),
                "attributes": dict(attributes or {}),
            }
        )
        return self

    # -- serialization ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "kind": self.kind,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "status_message": self.status_message,
            "attributes": self.attributes,
            "events": self.events,
            "service": self.service,
            "environment": self.environment,
            "release": self.release,
            "session_id": self.session_id,
            "user_id": self.user_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Span:
        known = {
            "trace_id",
            "span_id",
            "parent_span_id",
            "name",
            "kind",
            "start_time",
            "end_time",
            "status",
            "status_message",
            "attributes",
            "events",
            "service",
            "environment",
            "release",
            "session_id",
            "user_id",
        }
        payload = {k: v for k, v in data.items() if k in known}
        payload.setdefault("name", "unnamed")
        payload.setdefault("kind", SpanKind.CUSTOM)
        if not payload.get("trace_id"):
            payload["trace_id"] = ids.new_trace_id()
        if not payload.get("span_id"):
            payload["span_id"] = ids.new_span_id()
        payload["attributes"] = dict(payload.get("attributes") or {})
        payload["events"] = list(payload.get("events") or [])
        payload["start_time"] = float(payload.get("start_time") or _now())
        if payload.get("end_time") is not None:
            payload["end_time"] = float(payload["end_time"])
        payload.setdefault("status", Status.UNSET)
        return cls(**payload)  # type: ignore[arg-type]


@dataclass
class TraceSummary:
    """Denormalized rollup of a trace, used by lists, gates and analysis.

    Recomputed from spans rather than incrementally maintained: traces are
    small (tens to low thousands of spans) and recomputation removes a whole
    class of drift bugs between the rollup and its spans.
    """

    trace_id: str
    root_name: str = ""
    service: str = "unknown-service"
    environment: str = "dev"
    release: str = "unknown"
    start_time: float = 0.0
    end_time: float = 0.0
    duration_ms: float = 0.0
    span_count: int = 0
    error_count: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    retriever_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    status: str = Status.OK
    session_id: str | None = None
    user_id: str | None = None
    run_id: str | None = None
    case_id: str | None = None
    models: list[str] = field(default_factory=list)
    dimensions: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def failed(self) -> bool:
        return self.status == Status.ERROR

    def to_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        data["total_tokens"] = self.total_tokens
        return data


@dataclass
class EvalResult:
    """One scorer's verdict on one trace or case."""

    scorer: str
    score: float
    passed: bool
    trace_id: str | None = None
    case_id: str | None = None
    run_id: str | None = None
    label: str | None = None
    explanation: str | None = None
    created_at: float = field(default_factory=_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalResult:
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class RunMeta:
    """An evaluation run: the unit a CI gate compares against a baseline."""

    run_id: str
    suite: str = "default"
    label: str | None = None
    git_sha: str | None = None
    branch: str | None = None
    created_at: float = field(default_factory=_now)
    case_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def span_tree(spans: Iterable[Span]) -> dict[str | None, list[Span]]:
    """Group spans by parent id, ordered by start time."""
    tree: dict[str | None, list[Span]] = {}
    for span in sorted(spans, key=lambda s: s.start_time):
        tree.setdefault(span.parent_span_id, []).append(span)
    return tree


def critical_path(spans: Iterable[Span]) -> list[Span]:
    """Return the slowest root-to-leaf chain of a trace.

    Used by the latency root-cause view: the answer to "why was this trace
    slow" is almost always a single leaf on this path, not the aggregate.
    """
    spans = list(spans)
    if not spans:
        return []
    by_parent = span_tree(spans)
    roots = by_parent.get(None) or []
    if not roots:
        # Orphaned trace fragment: treat the earliest span as the root.
        roots = [min(spans, key=lambda s: s.start_time)]

    def walk(node: Span) -> tuple[float, list[Span]]:
        children = by_parent.get(node.span_id, [])
        best_cost, best_chain = 0.0, []
        for child in children:
            cost, chain = walk(child)
            if cost > best_cost:
                best_cost, best_chain = cost, chain
        return (node.duration_ms or 0.0) + best_cost, [node] + best_chain

    return max((walk(root) for root in roots), key=lambda pair: pair[0])[1]
