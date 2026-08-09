"""Span exporters.

An exporter is anything with ``export(spans) -> None`` and ``shutdown()``.
Exporters are intentionally dumb: batching, retries scheduling and sampling
live in the processor layer, so a user-written exporter is ~10 lines.

All exporters swallow their own errors and account them, because dropping
telemetry is always better than breaking the application that emits it.
"""

from __future__ import annotations

import gzip
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

from ..core.model import Span


class Exporter:
    """Base class. Subclasses override :meth:`export`."""

    name = "exporter"

    def export(self, spans: Sequence[Span]) -> None:  # pragma: no cover
        raise NotImplementedError

    def shutdown(self) -> None:
        """Release resources. Must be idempotent."""

    # Exporters report drops so `tracemind doctor` can prove data loss.
    dropped = 0
    exported = 0


class MemoryExporter(Exporter):
    """Collects spans in memory. The backbone of the test suite."""

    name = "memory"

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self._lock = threading.Lock()

    def export(self, spans: Sequence[Span]) -> None:
        with self._lock:
            self.spans.extend(spans)
            self.exported += len(spans)

    def clear(self) -> None:
        with self._lock:
            self.spans.clear()

    def by_name(self, name: str) -> list[Span]:
        return [span for span in self.spans if span.name == name]

    def traces(self) -> dict[str, list[Span]]:
        grouped: dict[str, list[Span]] = {}
        for span in self.spans:
            grouped.setdefault(span.trace_id, []).append(span)
        return grouped


class ConsoleExporter(Exporter):
    """Human-readable tree output for local development."""

    name = "console"

    def __init__(self, stream: Any = None, verbose: bool = False) -> None:
        self.stream = stream or sys.stderr
        self.verbose = verbose

    def export(self, spans: Sequence[Span]) -> None:
        for span in spans:
            duration = span.duration_ms
            marker = "x" if span.failed else "-"
            line = (
                (
                    f"{marker} [{span.kind:<9}] {span.name:<28} "
                    f"{duration:8.1f}ms  trace={span.trace_id[:8]}"
                )
                if duration is not None
                else (
                    f"{marker} [{span.kind:<9}] {span.name:<28}   (open)  trace={span.trace_id[:8]}"
                )
            )
            print(line, file=self.stream)
            if self.verbose and span.attributes:
                for key in sorted(span.attributes):
                    print(f"      {key} = {span.attributes[key]!r}", file=self.stream)
            self.exported += 1


class JsonlFileExporter(Exporter):
    """Append-only JSONL sink.

    JSONL is the archival format for TraceMind: it survives schema changes, is
    trivially shardable, replays into any store, and can be tailed by other
    tooling. ``tracemind ingest`` reads exactly this format.
    """

    name = "jsonl"

    def __init__(self, path: str | os.PathLike[str], fsync: bool = False) -> None:
        self.path = str(path)
        self.fsync = fsync
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()
        self._handle = open(self.path, "a", encoding="utf-8")

    def export(self, spans: Sequence[Span]) -> None:
        with self._lock:
            if self._handle.closed:
                return
            for span in spans:
                self._handle.write(json.dumps(span.to_dict(), default=str) + "\n")
            self._handle.flush()
            if self.fsync:
                os.fsync(self._handle.fileno())
            self.exported += len(spans)

    def shutdown(self) -> None:
        with self._lock:
            if not self._handle.closed:
                self._handle.close()


class SqliteExporter(Exporter):
    """Writes straight into a local TraceMind store.

    This is what makes single-process usage genuinely zero-infrastructure:
    no collector, no server, no network — a ``.db`` file you can open with the
    dashboard afterwards.
    """

    name = "sqlite"

    def __init__(self, path: str | os.PathLike[str]) -> None:
        from ..store.store import TraceStore  # local import: keeps core light

        self.store = TraceStore(path)

    def export(self, spans: Sequence[Span]) -> None:
        try:
            self.store.write_spans(spans)
            self.exported += len(spans)
        except Exception:
            self.dropped += len(spans)

    def shutdown(self) -> None:
        self.store.close()


class HttpExporter(Exporter):
    """POSTs batches to a TraceMind collector.

    Retries use full jitter exponential backoff and give up rather than block
    the worker thread forever. 4xx responses (other than 429) are treated as
    permanent and dropped immediately — retrying a schema error is pure waste.
    """

    name = "http"

    def __init__(
        self,
        endpoint: str = "http://localhost:4318/v1/traces",
        headers: dict[str, str] | None = None,
        timeout: float = 10.0,
        max_retries: int = 3,
        compress: bool = True,
        api_key: str | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.headers = dict(headers or {})
        self.timeout = timeout
        self.max_retries = max_retries
        self.compress = compress
        key = api_key or os.getenv("TRACEMIND_API_KEY")
        if key:
            self.headers["Authorization"] = f"Bearer {key}"

    def export(self, spans: Sequence[Span]) -> None:
        if not spans:
            return
        body = json.dumps({"spans": [span.to_dict() for span in spans]}, default=str).encode(
            "utf-8"
        )
        headers = {"Content-Type": "application/json", **self.headers}
        if self.compress:
            body = gzip.compress(body)
            headers["Content-Encoding"] = "gzip"

        for attempt in range(self.max_retries + 1):
            try:
                request = urllib.request.Request(
                    self.endpoint, data=body, headers=headers, method="POST"
                )
                with urllib.request.urlopen(request, timeout=self.timeout):
                    self.exported += len(spans)
                    return
            except urllib.error.HTTPError as exc:
                permanent = 400 <= exc.code < 500 and exc.code != 429
                if permanent or attempt == self.max_retries:
                    self.dropped += len(spans)
                    return
            except Exception:
                if attempt == self.max_retries:
                    self.dropped += len(spans)
                    return
            time.sleep(random.uniform(0, min(2**attempt * 0.25, 5.0)))


class CallbackExporter(Exporter):
    """Adapter for user code: forward spans to any callable."""

    name = "callback"

    def __init__(self, fn: Callable[[Sequence[Span]], None]) -> None:
        self.fn = fn

    def export(self, spans: Sequence[Span]) -> None:
        try:
            self.fn(spans)
            self.exported += len(spans)
        except Exception:
            self.dropped += len(spans)


class MultiExporter(Exporter):
    """Fan-out. One failing exporter never starves the others."""

    name = "multi"

    def __init__(self, *exporters: Exporter) -> None:
        self.exporters = list(exporters)

    def export(self, spans: Sequence[Span]) -> None:
        for exporter in self.exporters:
            try:
                exporter.export(spans)
            except Exception:
                exporter.dropped += len(spans)

    def shutdown(self) -> None:
        for exporter in self.exporters:
            try:
                exporter.shutdown()
            except Exception:
                pass


def exporter_from_env() -> Exporter:
    """Build an exporter from environment variables.

    ``TRACEMIND_EXPORTER`` = ``console`` | ``jsonl`` | ``sqlite`` | ``http`` | ``none``
    Twelve-factor by default so the same image works on a laptop and in prod.
    """
    kind = (os.getenv("TRACEMIND_EXPORTER") or "console").strip().lower()
    if kind in ("none", "noop", "off"):
        return Exporter()
    if kind == "jsonl":
        return JsonlFileExporter(os.getenv("TRACEMIND_FILE", "tracemind.jsonl"))
    if kind == "sqlite":
        return SqliteExporter(os.getenv("TRACEMIND_DB", "tracemind.db"))
    if kind == "http":
        return HttpExporter(os.getenv("TRACEMIND_ENDPOINT", "http://localhost:4318/v1/traces"))
    return ConsoleExporter(verbose=os.getenv("TRACEMIND_VERBOSE") == "1")
