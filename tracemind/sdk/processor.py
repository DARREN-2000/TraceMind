"""Span processors: batching, back-pressure and tail sampling.

Why tail sampling matters here more than in classic APM: LLM traces are big
(payloads) and expensive to store, but the interesting ones are rare — errors,
slow tails, expensive outliers, low eval scores. Head sampling at 5% throws
away exactly the traces an engineer needs. TraceMind therefore buffers a trace
until its root closes and then decides, so it can keep 100% of failures and
1% of the boring successes.
"""

from __future__ import annotations

import atexit
import queue
import random
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..core import semconv
from ..core.model import Span
from .exporters import Exporter


class SpanProcessor:
    """Receives finished spans and forwards them to an exporter."""

    def on_end(self, span: Span) -> None:  # pragma: no cover
        raise NotImplementedError

    def flush(self, timeout: float = 5.0) -> bool:
        return True

    def shutdown(self, timeout: float = 5.0) -> None:
        self.flush(timeout)


class SimpleSpanProcessor(SpanProcessor):
    """Exports synchronously. Predictable, slow, ideal for tests and scripts."""

    def __init__(self, exporter: Exporter) -> None:
        self.exporter = exporter

    def on_end(self, span: Span) -> None:
        self.exporter.export([span])

    def shutdown(self, timeout: float = 5.0) -> None:
        self.exporter.shutdown()


class BatchSpanProcessor(SpanProcessor):
    """Bounded-queue, background-thread batching processor.

    The queue is bounded and drops on overflow *by design*: an unbounded
    telemetry queue is a memory leak with a countdown, and blocking the caller
    turns an observability hiccup into a user-facing outage. Drops are counted
    and surfaced by :meth:`stats`.
    """

    def __init__(
        self,
        exporter: Exporter,
        max_queue_size: int = 8192,
        max_batch_size: int = 256,
        schedule_delay_ms: float = 1000.0,
        register_atexit: bool = True,
    ) -> None:
        self.exporter = exporter
        self.max_batch_size = max_batch_size
        self.schedule_delay = schedule_delay_ms / 1000.0
        self._queue: queue.Queue[Span | None] = queue.Queue(maxsize=max_queue_size)
        self._dropped = 0
        self._exported = 0
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._flush_done = threading.Event()
        self._worker = threading.Thread(
            target=self._run, name="tracemind-batch-processor", daemon=True
        )
        self._worker.start()
        if register_atexit:
            atexit.register(self.shutdown)

    # -- public ----------------------------------------------------------
    def on_end(self, span: Span) -> None:
        if self._stopped.is_set():
            return
        try:
            self._queue.put_nowait(span)
        except queue.Full:
            with self._lock:
                self._dropped += 1

    def flush(self, timeout: float = 5.0) -> bool:
        deadline = time.time() + timeout
        while not self._queue.empty() and time.time() < deadline:
            time.sleep(0.01)
        return self._queue.empty()

    def shutdown(self, timeout: float = 5.0) -> None:
        if self._stopped.is_set():
            return
        self.flush(timeout)
        self._stopped.set()
        try:
            self._queue.put_nowait(None)  # sentinel
        except queue.Full:
            pass
        self._worker.join(timeout=timeout)
        self.exporter.shutdown()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "queued": self._queue.qsize(),
                "dropped": self._dropped,
                "exported": self._exported,
            }

    # -- internals -------------------------------------------------------
    def _run(self) -> None:
        batch: list[Span] = []
        last_flush = time.time()
        while True:
            timeout = max(0.0, self.schedule_delay - (time.time() - last_flush))
            try:
                item = self._queue.get(timeout=timeout or 0.05)
                if item is None:
                    self._export(batch)
                    return
                batch.append(item)
            except queue.Empty:
                pass
            due = (time.time() - last_flush) >= self.schedule_delay
            if len(batch) >= self.max_batch_size or (batch and due):
                self._export(batch)
                batch = []
                last_flush = time.time()
            elif due:
                last_flush = time.time()
            if self._stopped.is_set() and self._queue.empty():
                self._export(batch)
                return

    def _export(self, batch: list[Span]) -> None:
        if not batch:
            return
        try:
            self.exporter.export(list(batch))
            with self._lock:
                self._exported += len(batch)
        except Exception:
            with self._lock:
                self._dropped += len(batch)
        batch.clear()


@dataclass
class TailSamplingPolicy:
    """Keep-decision inputs, evaluated once per completed trace.

    Ordering is "keep if any rule says keep": interesting-ness is a union, not
    an intersection. ``base_rate`` is the floor that keeps aggregate metrics
    unbiased for the boring majority.
    """

    base_rate: float = 0.1
    keep_errors: bool = True
    slow_ms: float | None = 5000.0
    expensive_usd: float | None = 0.05
    min_spans: int | None = None
    keep_sessions: frozenset[str] = field(default_factory=frozenset)
    always_keep_attribute: str | None = None

    def decide(self, spans: Sequence[Span]) -> tuple[bool, str]:
        if not spans:
            return False, "empty"
        if self.keep_errors and any(span.failed for span in spans):
            return True, "error"
        if self.always_keep_attribute and any(
            span.get(self.always_keep_attribute) for span in spans
        ):
            return True, "attribute"
        session = next((s.session_id for s in spans if s.session_id), None)
        if session and session in self.keep_sessions:
            return True, "session"
        if self.min_spans is not None and len(spans) >= self.min_spans:
            return True, "span_count"
        if self.slow_ms is not None:
            root_ms = max((span.duration_ms or 0.0) for span in spans)
            if root_ms >= self.slow_ms:
                return True, "slow"
        if self.expensive_usd is not None:
            cost = sum(float(span.get(semconv.COST_USD) or 0.0) for span in spans)
            if cost >= self.expensive_usd:
                return True, "expensive"
        if random.random() < self.base_rate:
            return True, "base_rate"
        return False, "sampled_out"


class TailSamplingProcessor(SpanProcessor):
    """Buffers each trace until its root closes, then applies a policy.

    Safety valves, because buffering unbounded traces is how observability
    agents OOM production: a per-trace span cap, a global buffered-trace cap
    (oldest evicted first, and evicted traces are force-kept so data loss is
    visible rather than silent), and a wall-clock timeout for traces whose root
    never ends because the process crashed mid-request.
    """

    def __init__(
        self,
        downstream: SpanProcessor,
        policy: TailSamplingPolicy | None = None,
        max_traces: int = 2000,
        max_spans_per_trace: int = 2000,
        trace_timeout_s: float = 300.0,
    ) -> None:
        self.downstream = downstream
        self.policy = policy or TailSamplingPolicy()
        self.max_traces = max_traces
        self.max_spans_per_trace = max_spans_per_trace
        self.trace_timeout_s = trace_timeout_s
        self._buffers: dict[str, list[Span]] = {}
        self._first_seen: dict[str, float] = {}
        self._lock = threading.Lock()
        self.kept = 0
        self.discarded = 0
        self.reasons: dict[str, int] = {}

    def on_end(self, span: Span) -> None:
        with self._lock:
            buffer = self._buffers.setdefault(span.trace_id, [])
            self._first_seen.setdefault(span.trace_id, time.time())
            if len(buffer) < self.max_spans_per_trace:
                buffer.append(span)
            ready: list[tuple[str, list[Span], bool]] = []
            if span.is_root:
                ready.append((span.trace_id, self._buffers.pop(span.trace_id), False))
                self._first_seen.pop(span.trace_id, None)
            ready.extend(self._evict_locked())
        for trace_id, spans, forced in ready:
            self._emit(trace_id, spans, forced)

    def _evict_locked(self) -> list[tuple[str, list[Span], bool]]:
        evicted: list[tuple[str, list[Span], bool]] = []
        now = time.time()
        for trace_id, started in list(self._first_seen.items()):
            if now - started > self.trace_timeout_s:
                evicted.append((trace_id, self._buffers.pop(trace_id, []), True))
                self._first_seen.pop(trace_id, None)
        while len(self._buffers) > self.max_traces:
            oldest = min(self._first_seen, key=self._first_seen.get)  # type: ignore[arg-type]
            evicted.append((oldest, self._buffers.pop(oldest, []), True))
            self._first_seen.pop(oldest, None)
        return evicted

    def _emit(self, trace_id: str, spans: list[Span], forced: bool) -> None:
        if not spans:
            return
        keep, reason = (True, "forced_incomplete") if forced else self.policy.decide(spans)
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        if not keep:
            self.discarded += len(spans)
            return
        self.kept += len(spans)
        for span in spans:
            span.set("tracemind.sampling.reason", reason)
            self.downstream.on_end(span)

    def flush(self, timeout: float = 5.0) -> bool:
        with self._lock:
            pending = [(tid, spans, True) for tid, spans in self._buffers.items()]
            self._buffers.clear()
            self._first_seen.clear()
        for trace_id, spans, forced in pending:
            self._emit(trace_id, spans, forced)
        return self.downstream.flush(timeout)

    def shutdown(self, timeout: float = 5.0) -> None:
        self.flush(timeout)
        self.downstream.shutdown(timeout)
