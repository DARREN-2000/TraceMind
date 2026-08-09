"""Deterministic replay and counterfactual re-runs.

The debugging loop for LLM systems is broken: a trace tells you *what*
happened, but the only way to test a fix is to re-run the whole pipeline and
hope the same conditions reappear. Replay closes that loop.

Two modes:

* **Deterministic replay** — re-execute the recorded flow with every model and
  tool call served from the trace itself. No network, no cost, no variance.
  Useful for testing orchestration/parsing changes, and in CI.
* **Counterfactual replay** — change one variable (model, temperature, prompt,
  a single tool's output) and let *only the affected calls* hit the live
  provider, replaying everything else. This is what turns "I think the new
  prompt fixes it" into a diff.

The cassette is the trace. There is no second recording format to maintain,
which means anything you captured in production is replayable by definition.
"""

from __future__ import annotations

import copy
import difflib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core import semconv
from ..core.model import Span, SpanKind, Status
from ..store.store import TraceStore


class ReplayMiss(Exception):
    """Raised when a replayed call has no recorded counterpart."""


@dataclass
class Cassette:
    """Recorded model/tool interactions from a single trace, keyed for lookup.

    Matching is by ``(kind, name, occurrence)`` rather than by hashing inputs.
    Input hashing looks more rigorous but breaks on any harmless change
    (a timestamp in the prompt, a reordered dict), and a cassette that misses
    constantly is a cassette nobody uses. Occurrence ordering replays
    faithfully for the common case, and misses are explicit, never silent.
    """

    trace_id: str
    entries: dict[tuple[str, str], list[dict[str, Any]]] = field(default_factory=dict)
    cursor: dict[tuple[str, str], int] = field(default_factory=dict)
    misses: list[str] = field(default_factory=list)
    hits: int = 0

    @classmethod
    def from_spans(cls, trace_id: str, spans: Sequence[Span]) -> Cassette:
        cassette = cls(trace_id=trace_id)
        for span in sorted(spans, key=lambda item: item.start_time):
            if span.kind == SpanKind.LLM:
                payload = {
                    "output": span.get(semconv.LLM_COMPLETION),
                    "model": span.get(semconv.LLM_RESPONSE_MODEL) or span.get(semconv.LLM_MODEL),
                    "input_tokens": span.get(semconv.LLM_INPUT_TOKENS),
                    "output_tokens": span.get(semconv.LLM_OUTPUT_TOKENS),
                    "finish_reason": span.get(semconv.LLM_FINISH_REASON),
                    "prompt": span.get(semconv.LLM_PROMPT),
                    "error": span.status_message if span.failed else None,
                    "duration_ms": span.duration_ms,
                    "cost_usd": span.get(semconv.COST_USD),
                }
            elif span.kind in (SpanKind.TOOL, SpanKind.RETRIEVER):
                payload = {
                    "output": span.get(semconv.TOOL_OUTPUT)
                    or span.get(semconv.RETRIEVAL_DOC_COUNT),
                    "input": span.get(semconv.TOOL_INPUT),
                    "error": span.status_message if span.failed else None,
                    "duration_ms": span.duration_ms,
                }
            else:
                continue
            cassette.entries.setdefault((span.kind, span.name), []).append(payload)
        return cassette

    def next(self, kind: str, name: str) -> dict[str, Any]:
        key = (kind, name)
        recorded = self.entries.get(key) or []
        index = self.cursor.get(key, 0)
        if index >= len(recorded):
            self.misses.append(f"{kind}:{name}#{index}")
            raise ReplayMiss(
                f"no recorded {kind} call '{name}' at occurrence {index} "
                f"in trace {self.trace_id} (recorded {len(recorded)})"
            )
        self.cursor[key] = index + 1
        self.hits += 1
        return copy.deepcopy(recorded[index])

    def reset(self) -> None:
        self.cursor.clear()
        self.misses.clear()
        self.hits = 0

    @property
    def coverage(self) -> float:
        total = self.hits + len(self.misses)
        return self.hits / total if total else 1.0


@dataclass
class Mutation:
    """A single counterfactual change applied to a replay."""

    model: str | None = None
    temperature: float | None = None
    prompt_replace: tuple[str, str] | None = None
    system_prompt: str | None = None
    tool_outputs: dict[str, Any] = field(default_factory=dict)
    live_kinds: tuple[str, ...] = ()

    def describe(self) -> str:
        parts = []
        if self.model:
            parts.append(f"model={self.model}")
        if self.temperature is not None:
            parts.append(f"temperature={self.temperature}")
        if self.prompt_replace:
            parts.append(f"prompt s/{self.prompt_replace[0]}/{self.prompt_replace[1]}/")
        if self.system_prompt:
            parts.append("system_prompt=<overridden>")
        for tool in self.tool_outputs:
            parts.append(f"tool[{tool}]=<stubbed>")
        return ", ".join(parts) or "no changes (deterministic replay)"

    def applies_to_llm(self) -> bool:
        return any(
            [self.model, self.temperature is not None, self.prompt_replace, self.system_prompt]
        )


class ReplaySession:
    """Serves recorded results, optionally letting mutated calls run live.

    Wire it into an app by routing model/tool invocations through
    :meth:`llm` and :meth:`tool`. The integrations package does this
    automatically for the supported clients.
    """

    def __init__(
        self,
        cassette: Cassette,
        mutation: Mutation | None = None,
        live_llm: Callable[[str, dict[str, Any]], Any] | None = None,
        strict: bool = False,
    ) -> None:
        self.cassette = cassette
        self.mutation = mutation or Mutation()
        self.live_llm = live_llm
        self.strict = strict
        self.live_calls = 0
        self.log: list[dict[str, Any]] = []

    def llm(self, name: str, prompt: str, **kwargs: Any) -> Any:
        """Return the recorded completion, or call live if this call mutated."""
        mutated = self.mutation.applies_to_llm()
        effective_prompt = prompt
        if self.mutation.prompt_replace:
            old, new = self.mutation.prompt_replace
            effective_prompt = prompt.replace(old, new)
        if mutated and self.live_llm is not None:
            options = dict(kwargs)
            if self.mutation.model:
                options["model"] = self.mutation.model
            if self.mutation.temperature is not None:
                options["temperature"] = self.mutation.temperature
            if self.mutation.system_prompt:
                options["system"] = self.mutation.system_prompt
            self.live_calls += 1
            output = self.live_llm(effective_prompt, options)
            self.log.append({"span": name, "source": "live", "prompt": effective_prompt})
            return output
        try:
            entry = self.cassette.next(SpanKind.LLM, name)
        except ReplayMiss:
            if self.strict:
                raise
            self.log.append({"span": name, "source": "miss"})
            return None
        self.log.append({"span": name, "source": "cassette"})
        if entry.get("error"):
            raise RuntimeError(f"replayed failure: {entry['error']}")
        return entry.get("output")

    def tool(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if name in self.mutation.tool_outputs:
            self.log.append({"span": name, "source": "stub"})
            return self.mutation.tool_outputs[name]
        try:
            entry = self.cassette.next(SpanKind.TOOL, name)
        except ReplayMiss:
            if self.strict:
                raise
            self.log.append({"span": name, "source": "miss"})
            return None
        self.log.append({"span": name, "source": "cassette"})
        if entry.get("error"):
            raise RuntimeError(f"replayed tool failure: {entry['error']}")
        return entry.get("output")


@dataclass
class ReplayDiff:
    trace_id: str
    mutation: str
    original_output: Any
    new_output: Any
    changed: bool
    similarity: float
    unified_diff: str
    original_status: str
    new_status: str
    original_cost_usd: float
    new_cost_usd: float
    original_duration_ms: float
    new_duration_ms: float
    cassette_coverage: float
    live_calls: int
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def summary(self) -> str:
        verdict = "CHANGED" if self.changed else "identical"
        lines = [
            f"replay of {self.trace_id[:12]} — {self.mutation}",
            f"  output      {verdict} (similarity {self.similarity:.2f})",
            f"  status      {self.original_status} -> {self.new_status}",
            f"  cost        ${self.original_cost_usd:.5f} -> ${self.new_cost_usd:.5f}",
            f"  duration    {self.original_duration_ms:.0f}ms -> {self.new_duration_ms:.0f}ms",
            f"  cassette    {self.cassette_coverage:.0%} hit, {self.live_calls} live call(s)",
        ]
        if self.unified_diff:
            lines.append("  diff:")
            lines.extend(f"    {line}" for line in self.unified_diff.splitlines()[:40])
        for note in self.notes:
            lines.append(f"  note: {note}")
        return "\n".join(lines)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, sort_keys=True, default=str)


def _similarity(left: str, right: str) -> float:
    if not left and not right:
        return 1.0
    return difflib.SequenceMatcher(None, left, right).ratio()


def replay(
    store: TraceStore,
    trace_id: str,
    target: Callable[[Any, ReplaySession], Any] | None = None,
    mutation: Mutation | None = None,
    *,
    live_llm: Callable[[str, dict[str, Any]], Any] | None = None,
    strict: bool = False,
) -> ReplayDiff:
    """Replay one trace and diff the result against what originally happened.

    ``target`` is the application entry point, called as
    ``target(input, session)``. If omitted, the replay is a *dry* one: it
    validates that the trace is fully replayable and reports cassette coverage,
    which is still useful as a CI check that traces stay debuggable.
    """
    spans = store.get_trace_spans(trace_id)
    if not spans:
        raise ValueError(f"trace {trace_id} not found")

    root = next((span for span in spans if span.is_root), spans[0])
    cassette = Cassette.from_spans(trace_id, spans)
    session = ReplaySession(cassette, mutation, live_llm=live_llm, strict=strict)

    original_output = None
    original_input = None
    for span in spans:
        if span.kind == SpanKind.LLM:
            original_output = span.get(semconv.LLM_COMPLETION) or original_output
            original_input = original_input or span.get(semconv.LLM_PROMPT)
    original_output = root.get("tracemind.output") or original_output
    original_input = root.get("tracemind.input") or original_input

    notes: list[str] = []
    new_output: Any = None
    new_status = root.status
    import time as _time

    began = _time.time()
    if target is None:
        for span in spans:
            if span.kind in (SpanKind.LLM, SpanKind.TOOL):
                try:
                    cassette.next(span.kind, span.name)
                except ReplayMiss:
                    pass
        new_output = original_output
        notes.append("dry replay: no target supplied, so only cassette completeness was checked")
    else:
        try:
            new_output = target(original_input, session)
            new_status = Status.OK
        except Exception as exc:
            new_status = Status.ERROR
            new_output = f"{type(exc).__name__}: {exc}"
            notes.append("replay raised an exception")
    elapsed_ms = (_time.time() - began) * 1000.0

    left, right = _text(original_output), _text(new_output)
    similarity = _similarity(left, right)
    diff = (
        "\n".join(
            difflib.unified_diff(
                left.splitlines(),
                right.splitlines(),
                fromfile="original",
                tofile="replayed",
                lineterm="",
                n=1,
            )
        )
        if left != right
        else ""
    )

    if cassette.misses:
        notes.append(
            f"{len(cassette.misses)} call(s) had no recording "
            f"({', '.join(cassette.misses[:5])}) — the replayed path diverged from the original"
        )
    if mutation and mutation.applies_to_llm() and live_llm is None:
        notes.append(
            "a model-level mutation was requested but no live_llm was provided, "
            "so recorded outputs were served unchanged"
        )

    original_cost = sum(float(span.get(semconv.COST_USD) or 0.0) for span in spans)

    return ReplayDiff(
        trace_id=trace_id,
        mutation=(mutation or Mutation()).describe(),
        original_output=original_output,
        new_output=new_output,
        changed=left != right,
        similarity=similarity,
        unified_diff=diff,
        original_status=root.status,
        new_status=new_status,
        original_cost_usd=original_cost,
        new_cost_usd=0.0 if session.live_calls == 0 else original_cost,
        original_duration_ms=root.duration_ms or 0.0,
        new_duration_ms=elapsed_ms,
        cassette_coverage=cassette.coverage,
        live_calls=session.live_calls,
        notes=notes,
    )


def replay_many(
    store: TraceStore,
    trace_ids: Sequence[str],
    target: Callable[[Any, ReplaySession], Any] | None = None,
    mutation: Mutation | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Replay a batch and summarize how many outputs the change moved.

    This is the "would this prompt fix have helped?" report: apply the
    counterfactual to every historical failure and count how many flip.
    """
    diffs = []
    errors = []
    for trace_id in trace_ids:
        try:
            diffs.append(replay(store, trace_id, target, mutation, **kwargs))
        except Exception as exc:
            errors.append({"trace_id": trace_id, "error": f"{type(exc).__name__}: {exc}"})
    changed = [item for item in diffs if item.changed]
    fixed = [
        item
        for item in diffs
        if item.original_status == Status.ERROR and item.new_status == Status.OK
    ]
    broken = [
        item
        for item in diffs
        if item.original_status == Status.OK and item.new_status == Status.ERROR
    ]
    return {
        "mutation": (mutation or Mutation()).describe(),
        "replayed": len(diffs),
        "errors": errors,
        "changed": len(changed),
        "changed_share": len(changed) / len(diffs) if diffs else 0.0,
        "fixed": [item.trace_id for item in fixed],
        "newly_broken": [item.trace_id for item in broken],
        "mean_similarity": (sum(item.similarity for item in diffs) / len(diffs) if diffs else 1.0),
        "mean_cassette_coverage": (
            sum(item.cassette_coverage for item in diffs) / len(diffs) if diffs else 1.0
        ),
        "diffs": [item.to_dict() for item in diffs],
    }
