"""HTTP server: OTLP-ish ingest endpoint, JSON API, and the dashboard.

Built on ``http.server``. That is a deliberate constraint, not a shortcut:
the collector must be installable with ``pip install tracemind`` and runnable
inside a CI container with no wheels to build. Concurrency comes from
``ThreadingHTTPServer``; the workload is SQLite-bound, and the write path is
already serialized behind the store's lock, so an async framework would buy
nothing but a dependency tree.

Endpoints
---------
``POST /v1/traces``          ingest spans (native JSON or OTLP/JSON)
``GET  /api/stats``          headline metrics
``GET  /api/traces``         filtered trace list
``GET  /api/traces/{id}``    single trace with spans and evals
``GET  /api/rootcause``      ranked hypotheses for an outcome
``GET  /api/latency/{id}``   critical path + self-time for one trace
``GET  /api/cost``           spend breakdown
``GET  /api/drift``          compare two releases or runs
``GET  /api/runs``           eval runs
``GET  /api/timeseries``     bucketed traffic series
``GET  /healthz``            liveness
``GET  /``                   dashboard
"""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from ..alerts import rules as alerts_mod
from ..analysis import clustering as clustering_mod
from ..analysis import drift as drift_mod
from ..analysis import rootcause as rootcause_mod
from ..analysis import sessions as sessions_mod
from ..core.model import Span
from ..query import tql as tql_mod
from ..store.store import TraceStore

DASHBOARD_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard", "index.html"
)


def _nanos(value: Any) -> int:
    """OTLP encodes 64-bit nanosecond timestamps as strings; be liberal."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _otlp_to_spans(payload: dict[str, Any]) -> list[Span]:
    """Convert OTLP/JSON into TraceMind spans.

    Accepting OTLP means any existing OpenTelemetry SDK can point at TraceMind
    without adopting its client library — the difference between "try it in
    five minutes" and "schedule a migration".
    """
    from ..core import semconv
    from ..core.model import SpanKind

    def unwrap(value: dict[str, Any]) -> Any:
        for key in ("stringValue", "boolValue", "doubleValue"):
            if key in value:
                return value[key]
        if "intValue" in value:
            try:
                return int(value["intValue"])
            except (TypeError, ValueError):
                return value["intValue"]
        if "arrayValue" in value:
            return [unwrap(item) for item in value["arrayValue"].get("values", [])]
        return next(iter(value.values()), None)

    def attributes_of(items: Any) -> dict[str, Any]:
        if not isinstance(items, list):
            return {}
        result: dict[str, Any] = {}
        for item in items:
            if isinstance(item, dict) and "key" in item:
                value = item.get("value")
                result[str(item["key"])] = unwrap(value if isinstance(value, dict) else {})
        return result

    def infer_kind(name: str, attributes: dict[str, Any]) -> str:
        """Derive a TraceMind span kind from OTel GenAI semantic conventions.

        OTel's numeric span kind (client/server/internal) says nothing about
        whether a span is an LLM call, so it is useless for cost and
        root-cause analysis. The attributes do carry that signal, so we read
        them instead of trusting the enum.
        """
        explicit = attributes.get("tracemind.kind")
        if explicit and str(explicit) in SpanKind.ALL:
            return str(explicit)
        if semconv.LLM_MODEL in attributes or semconv.LLM_PROMPT in attributes:
            return SpanKind.LLM
        if semconv.TOOL_NAME in attributes or semconv.TOOL_INPUT in attributes:
            return SpanKind.TOOL
        if semconv.RETRIEVAL_QUERY in attributes or semconv.RETRIEVAL_TOP_K in attributes:
            return SpanKind.RETRIEVER
        prefix = name.split(".", 1)[0].lower()
        if prefix in SpanKind.ALL:
            return prefix
        return SpanKind.CUSTOM

    spans: list[Span] = []
    resource_spans = payload.get("resourceSpans")
    if not isinstance(resource_spans, list):
        return spans
    for resource_span in resource_spans:
        if not isinstance(resource_span, dict):
            continue
        resource_block = resource_span.get("resource")
        resource = attributes_of(
            resource_block.get("attributes") if isinstance(resource_block, dict) else []
        )
        scope_spans = resource_span.get("scopeSpans")
        if not isinstance(scope_spans, list):
            continue
        for scope_span in scope_spans:
            if not isinstance(scope_span, dict):
                continue
            for raw in scope_span.get("spans") or []:
                if not isinstance(raw, dict):
                    continue
                attributes = attributes_of(raw.get("attributes", []))
                start = _nanos(raw.get("startTimeUnixNano")) / 1e9
                end = _nanos(raw.get("endTimeUnixNano")) / 1e9 or None
                status = raw.get("status") if isinstance(raw.get("status"), dict) else {}
                spans.append(
                    Span(
                        name=raw.get("name", "span"),
                        kind=infer_kind(str(raw.get("name", "span")), attributes),
                        trace_id=raw.get("traceId", ""),
                        span_id=raw.get("spanId", ""),
                        parent_span_id=raw.get("parentSpanId") or None,
                        start_time=start,
                        end_time=end,
                        status="error" if status.get("code") == 2 else "ok",
                        status_message=status.get("message"),
                        attributes=attributes,
                        service=str(resource.get(semconv.SERVICE_NAME, "unknown-service")),
                        environment=str(resource.get(semconv.DEPLOYMENT_ENV, "dev")),
                        release=str(resource.get(semconv.SERVICE_VERSION, "unknown")),
                    )
                )
    return spans


class Handler(BaseHTTPRequestHandler):
    store: TraceStore
    api_key: str | None = None
    server_version = "TraceMind"
    sys_version = ""

    # -- plumbing ---------------------------------------------------------
    def log_message(self, format: str, *args: Any) -> None:
        if os.getenv("TRACEMIND_VERBOSE"):
            super().log_message(format, *args)

    def _send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload: Any, status: int = 200) -> None:
        self._send(status, json.dumps(payload, default=str).encode("utf-8"))

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _authorized(self) -> bool:
        if not self.api_key:
            return True
        header = self.headers.get("Authorization", "")
        return header == f"Bearer {self.api_key}"

    def do_OPTIONS(self) -> None:
        self._send(204, b"")

    # -- ingest -----------------------------------------------------------
    def do_POST(self) -> None:
        if not self._authorized():
            return self._error(401, "unauthorized")
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length > 32 * 1024 * 1024:
            return self._error(413, "payload too large")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError as exc:
            return self._error(400, f"invalid JSON: {exc}")

        if path in ("/v1/traces", "/api/spans"):
            try:
                if "resourceSpans" in payload:
                    spans = _otlp_to_spans(payload)
                else:
                    items = payload.get("spans", payload if isinstance(payload, list) else [])
                    spans = [Span.from_dict(item) for item in items]
                written = self.store.write_spans(spans)
                return self._json({"accepted": written})
            except Exception as exc:
                traceback.print_exc()
                return self._error(400, f"{type(exc).__name__}: {exc}")
        return self._error(404, f"no such endpoint: {path}")

    # -- reads ------------------------------------------------------------
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = {key: values[0] for key, values in parse_qs(parsed.query).items()}

        if path == "/healthz":
            return self._json({"status": "ok", "time": time.time()})
        if path in ("/", "/index.html", "/dashboard"):
            return self._dashboard()
        if path == "/metrics":
            # Prometheus scrapers do not send Authorization headers by default,
            # and this endpoint exposes counters, never payloads.
            return self._prometheus()
        if path == "/api/stream":
            if not self._authorized():
                return self._error(401, "unauthorized")
            return self._stream(query)
        if not self._authorized():
            return self._error(401, "unauthorized")

        try:
            routes: dict[str, Callable[[dict[str, str]], Any]] = {
                "/api/stats": self._stats,
                "/api/traces": self._traces,
                "/api/rootcause": self._rootcause,
                "/api/cost": self._cost,
                "/api/drift": self._drift,
                "/api/runs": self._runs,
                "/api/timeseries": self._timeseries,
                "/api/search": self._search,
                "/api/clusters": self._clusters,
                "/api/sessions": self._sessions,
                "/api/alerts": self._alerts,
            }
            if path in routes:
                return self._json(routes[path](query))
            if path.startswith("/api/traces/"):
                trace_id = path.rsplit("/", 1)[-1]
                detail = self.store.get_trace(trace_id)
                if detail is None:
                    return self._error(404, f"trace {trace_id} not found")
                return self._json(detail)
            if path.startswith("/api/latency/"):
                trace_id = path.rsplit("/", 1)[-1]
                spans = self.store.get_trace_spans(trace_id)
                if not spans:
                    return self._error(404, f"trace {trace_id} not found")
                return self._json(rootcause_mod.latency_breakdown(spans))
            return self._error(404, f"no such endpoint: {path}")
        except (tql_mod.TqlError, ValueError) as exc:
            # A query the caller can fix is their problem, not a server fault.
            # Returning 500 here would send people to the wrong logs.
            return self._error(400, str(exc))
        except Exception as exc:
            traceback.print_exc()
            return self._error(500, f"{type(exc).__name__}: {exc}")

    def do_HEAD(self) -> None:
        self.do_GET()

    # -- handlers ---------------------------------------------------------
    def _dashboard(self) -> None:
        try:
            with open(DASHBOARD_PATH, "rb") as handle:
                body = handle.read()
        except FileNotFoundError:
            return self._error(404, "dashboard asset missing")
        self._send(200, body, "text/html; charset=utf-8")

    def _since(self, query: dict[str, str]) -> float | None:
        hours = query.get("hours")
        if not hours:
            return None
        try:
            return time.time() - float(hours) * 3600
        except ValueError:
            return None

    def _stats(self, query: dict[str, str]) -> Any:
        return self.store.stats(since=self._since(query))

    def _traces(self, query: dict[str, str]) -> Any:
        traces = self.store.query_traces(
            limit=int(query.get("limit", 100)),
            offset=int(query.get("offset", 0)),
            status=query.get("status"),
            service=query.get("service"),
            environment=query.get("environment"),
            release=query.get("release"),
            run_id=query.get("run_id"),
            search=query.get("q"),
            since=self._since(query),
            min_duration_ms=(
                float(query["min_duration_ms"]) if query.get("min_duration_ms") else None
            ),
        )
        return {"traces": [trace.to_dict() for trace in traces]}

    def _rootcause(self, query: dict[str, str]) -> Any:
        outcome_name = query.get("outcome", "error")
        traces = self.store.query_traces(
            limit=int(query.get("limit", 5000)), since=self._since(query)
        )
        factory = rootcause_mod.OUTCOMES.get(outcome_name)
        if factory is None:
            raise ValueError(
                f"unknown outcome {outcome_name!r}; expected one of "
                f"{sorted(rootcause_mod.OUTCOMES)}"
            )
        kwargs: dict[str, Any] = {}
        if query.get("threshold_ms"):
            kwargs["threshold_ms"] = float(query["threshold_ms"])
        if query.get("threshold_usd"):
            kwargs["threshold_usd"] = float(query["threshold_usd"])
        outcome = factory(**kwargs)

        spans_by_trace = {}
        for trace in traces:
            if outcome(trace):
                spans_by_trace[trace.trace_id] = self.store.get_trace_spans(trace.trace_id)
            if len(spans_by_trace) >= 300:
                break

        report = rootcause_mod.analyze(
            traces,
            outcome,
            outcome_name=outcome_name,
            spans_by_trace=spans_by_trace,
            min_support=int(query.get("min_support", 5)),
        )
        return report.to_dict()

    def _cost(self, query: dict[str, str]) -> Any:
        traces = self.store.query_traces(
            limit=int(query.get("limit", 5000)), since=self._since(query)
        )
        spans = self.store.query_spans(kind="llm", limit=20000, since=self._since(query))
        return rootcause_mod.cost_breakdown(traces, spans)

    def _drift(self, query: dict[str, str]) -> Any:
        key = query.get("by", "release")
        baseline_value = query.get("baseline")
        candidate_value = query.get("candidate")
        if not baseline_value or not candidate_value:
            raise ValueError("baseline and candidate query parameters are required")
        selector = {"release": "release", "environment": "environment", "run": "run_id"}[key]
        baseline = self.store.query_traces(limit=20000, **{selector: baseline_value})
        candidate = self.store.query_traces(limit=20000, **{selector: candidate_value})
        report = drift_mod.compare(
            baseline,
            candidate,
            baseline_label=baseline_value,
            candidate_label=candidate_value,
        )
        payload = report.to_dict()
        payload["input_drift"] = drift_mod.input_drift(baseline, candidate)
        return payload

    def _runs(self, query: dict[str, str]) -> Any:
        return {"runs": self.store.list_runs(limit=int(query.get("limit", 50)))}

    def _timeseries(self, query: dict[str, str]) -> Any:
        return {
            "series": self.store.timeseries(
                bucket_s=int(query.get("bucket_s", 3600)), since=self._since(query)
            )
        }

    def _search(self, query: dict) -> Any:
        """TQL search. A bad query is a 400 with an explanation, never an empty list."""
        text = query.get("q", "")
        result = tql_mod.search(self.store, text)
        result["explanation"] = tql_mod.explain(text)
        return result

    def _clusters(self, query: dict) -> Any:
        since = self._since(query)
        traces = self.store.query_traces(limit=int(query.get("limit", 5000)), since=since)
        failed = [trace for trace in traces if trace.status == "error"]
        spans = []
        for trace in failed[:500]:
            spans.extend(self.store.get_trace_spans(trace.trace_id))
        report = clustering_mod.cluster_failures(spans, traces)
        report.pop("_objects", None)
        return report

    def _sessions(self, query: dict) -> Any:
        traces = self.store.query_traces(
            limit=int(query.get("limit", 5000)), since=self._since(query)
        )
        report = sessions_mod.session_report(traces, top=int(query.get("top", 20)))
        report.pop("_objects", None)
        return report

    def _alerts(self, query: dict) -> Any:
        alerts = alerts_mod.evaluate(self.store)
        return {
            "alerts": [alert.to_dict() for alert in alerts],
            "triggered": sum(1 for alert in alerts if alert.triggered),
        }

    def _prometheus(self) -> None:
        """Prometheus exposition.

        Deliberately a small set of counters and gauges rather than a histogram
        of everything: this endpoint exists so an existing Grafana/Alertmanager
        stack can watch LLM cost and failure rate next to the rest of the
        estate. Deep analysis stays in TraceMind, where the context lives.
        """
        now = time.time()
        window = 3600.0
        stats = self.store.stats()
        recent = self.store.stats(since=now - window)
        span_count = self.store.conn.execute("SELECT COUNT(*) FROM spans").fetchone()[0]
        lines = [
            "# HELP tracemind_traces_total Traces stored.",
            "# TYPE tracemind_traces_total counter",
            "tracemind_traces_total " + str(int(stats.get("traces") or 0)),
            "# HELP tracemind_spans_total Spans stored.",
            "# TYPE tracemind_spans_total counter",
            "tracemind_spans_total " + str(int(span_count or 0)),
            "# HELP tracemind_cost_usd_total Total recorded spend in USD.",
            "# TYPE tracemind_cost_usd_total counter",
            "tracemind_cost_usd_total " + repr(float(stats.get("cost_usd") or 0.0)),
            "# HELP tracemind_tokens_total Total recorded tokens.",
            "# TYPE tracemind_tokens_total counter",
            "tracemind_tokens_total " + str(int(stats.get("tokens") or 0)),
            "# HELP tracemind_error_rate Error rate over the last hour.",
            "# TYPE tracemind_error_rate gauge",
            "tracemind_error_rate " + repr(float(recent.get("error_rate") or 0.0)),
            "# HELP tracemind_p95_duration_ms p95 trace duration over the last hour.",
            "# TYPE tracemind_p95_duration_ms gauge",
            "tracemind_p95_duration_ms " + repr(float(recent.get("p95_duration_ms") or 0.0)),
            "# HELP tracemind_traces_last_hour Traces started in the last hour.",
            "# TYPE tracemind_traces_last_hour gauge",
            "tracemind_traces_last_hour " + str(int(recent.get("traces") or 0)),
            "# HELP tracemind_cost_usd_last_hour Spend in the last hour.",
            "# TYPE tracemind_cost_usd_last_hour gauge",
            "tracemind_cost_usd_last_hour " + repr(float(recent.get("cost_usd") or 0.0)),
        ]
        body = ("\n".join(lines) + "\n").encode("utf-8")
        self._send(200, body, "text/plain; version=0.0.4; charset=utf-8")

    def _stream(self, query: dict) -> None:
        """Server-sent events: new traces as they land.

        Polling the store beats a pub/sub bus here. The writer is SQLite, the
        reader is a dashboard tab, and a 1s poll costs one indexed query. The
        complexity budget is better spent on analysis.
        """
        try:
            interval = max(0.25, float(query.get("interval", 1.0)))
        except ValueError:
            interval = 1.0
        try:
            max_events = int(query.get("max_events", 0))
        except ValueError:
            max_events = 0
        only_errors = query.get("errors") in ("1", "true", "yes")

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        cursor = time.time()
        sent = 0
        try:
            while True:
                traces = self.store.query_traces(since=cursor, limit=200)
                fresh = sorted(traces, key=lambda trace: trace.start_time)
                for trace in fresh:
                    cursor = max(cursor, trace.start_time + 1e-6)
                    if only_errors and trace.status != "error":
                        continue
                    payload = json.dumps(trace.to_dict(), default=str)
                    self.wfile.write(("data: " + payload + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                    sent += 1
                    if max_events and sent >= max_events:
                        return
                self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
                time.sleep(interval)
        except (BrokenPipeError, ConnectionResetError):
            return


def create_server(
    db: str = "tracemind.db",
    host: str = "127.0.0.1",
    port: int = 4318,
    api_key: str | None = None,
) -> ThreadingHTTPServer:
    store = TraceStore(db)

    handler = type(
        "BoundHandler",
        (Handler,),
        {"store": store, "api_key": api_key or os.getenv("TRACEMIND_API_KEY")},
    )
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def serve(
    db: str = "tracemind.db",
    host: str = "127.0.0.1",
    port: int = 4318,
    api_key: str | None = None,
    background: bool = False,
) -> ThreadingHTTPServer:
    server = create_server(db, host, port, api_key)
    if background:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server
    base = "http://" + str(host) + ":" + str(port)
    print("TraceMind listening on " + base + "  (db: " + str(db) + ")")
    print("  dashboard  " + base + "/")
    print("  ingest     POST " + base + "/v1/traces")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        server.server_close()
    return server
