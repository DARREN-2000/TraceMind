"""SQLite-backed trace store.

Why SQLite and not Postgres/ClickHouse: the single hardest problem in
observability tooling adoption is that step one is "deploy a cluster".
TraceMind's storage layer is a file. It handles millions of spans on a laptop,
ships inside CI runners, and the same interface is implemented by heavier
backends behind :class:`TraceStore`'s method surface.

Engineering notes:

* WAL mode + ``busy_timeout`` so a writer never blocks the dashboard's readers.
* One connection per thread (``threading.local``). SQLite connections are not
  thread-safe, and sharing one with ``check_same_thread=False`` is a data-race
  waiting for production traffic.
* Spans are append-only and idempotent on ``(trace_id, span_id)``: retried
  exports must not duplicate data.
* Trace rollups are recomputed from spans, never incrementally patched.
* Attributes live in JSON *and* in a narrow indexed key/value table, so the
  root-cause engine can group by dimension without a full scan.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Sequence
from typing import Any

from ..analysis import cost as cost_mod
from ..core import semconv
from ..core.model import EvalResult, RunMeta, Span, SpanKind, Status, TraceSummary

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS spans (
    trace_id TEXT NOT NULL,
    span_id TEXT NOT NULL,
    parent_span_id TEXT,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    start_time REAL NOT NULL,
    end_time REAL,
    duration_ms REAL,
    status TEXT NOT NULL,
    status_message TEXT,
    service TEXT,
    environment TEXT,
    release TEXT,
    session_id TEXT,
    user_id TEXT,
    model TEXT,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    error_class TEXT,
    attributes TEXT NOT NULL DEFAULT '{}',
    events TEXT NOT NULL DEFAULT '[]',
    ingested_at REAL NOT NULL,
    PRIMARY KEY (trace_id, span_id)
);

CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id);
CREATE INDEX IF NOT EXISTS idx_spans_start ON spans(start_time DESC);
CREATE INDEX IF NOT EXISTS idx_spans_kind ON spans(kind, start_time DESC);
CREATE INDEX IF NOT EXISTS idx_spans_status ON spans(status, start_time DESC);
CREATE INDEX IF NOT EXISTS idx_spans_model ON spans(model, start_time DESC);

CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    root_name TEXT,
    service TEXT,
    environment TEXT,
    release TEXT,
    start_time REAL NOT NULL,
    end_time REAL,
    duration_ms REAL,
    span_count INTEGER DEFAULT 0,
    error_count INTEGER DEFAULT 0,
    llm_calls INTEGER DEFAULT 0,
    tool_calls INTEGER DEFAULT 0,
    retriever_calls INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    status TEXT,
    session_id TEXT,
    user_id TEXT,
    run_id TEXT,
    case_id TEXT,
    models TEXT DEFAULT '[]',
    dimensions TEXT NOT NULL DEFAULT '{}',
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_traces_start ON traces(start_time DESC);
CREATE INDEX IF NOT EXISTS idx_traces_status ON traces(status, start_time DESC);
CREATE INDEX IF NOT EXISTS idx_traces_run ON traces(run_id);
CREATE INDEX IF NOT EXISTS idx_traces_service ON traces(service, environment, start_time DESC);

-- Narrow, indexed projection of low-cardinality attributes. This is what makes
-- "group every dimension by failure rate" cheap enough to run interactively.
CREATE TABLE IF NOT EXISTS trace_dimensions (
    trace_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (trace_id, key, value)
);

CREATE INDEX IF NOT EXISTS idx_dim_key ON trace_dimensions(key, value);

CREATE TABLE IF NOT EXISTS evals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    trace_id TEXT,
    case_id TEXT,
    scorer TEXT NOT NULL,
    score REAL NOT NULL,
    passed INTEGER NOT NULL,
    label TEXT,
    explanation TEXT,
    metadata TEXT DEFAULT '{}',
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_evals_run ON evals(run_id, scorer);
CREATE INDEX IF NOT EXISTS idx_evals_trace ON evals(trace_id);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    suite TEXT,
    label TEXT,
    git_sha TEXT,
    branch TEXT,
    created_at REAL NOT NULL,
    case_count INTEGER DEFAULT 0,
    metadata TEXT DEFAULT '{}'
);
"""


def _json_loads(raw: Any, fallback: Any) -> Any:
    if raw is None:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


class TraceStore:
    """Read/write access to a TraceMind database file."""

    def __init__(self, path: str | os.PathLike[str] = "tracemind.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            parent = os.path.dirname(os.path.abspath(self.path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._local = threading.local()
        self._memory_conn: sqlite3.Connection | None = None
        self._write_lock = threading.Lock()
        self._init_schema()

    # -- connection management -------------------------------------------
    @property
    def conn(self) -> sqlite3.Connection:
        if self.path == ":memory:":
            # A shared in-memory DB would vanish per-connection, so tests get a
            # single connection guarded by the write lock.
            if self._memory_conn is None:
                self._memory_conn = self._connect()
            return self._memory_conn
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._connect()
            self._local.conn = conn
        return conn

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        with self._write_lock:
            self.conn.executescript(SCHEMA)
            self.conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    # -- writes ------------------------------------------------------------
    def write_spans(self, spans: Sequence[Span]) -> int:
        """Insert spans idempotently and refresh the affected trace rollups."""
        if not spans:
            return 0
        now = time.time()
        rows = []
        for span in spans:
            attributes = span.attributes or {}
            rows.append(
                (
                    span.trace_id,
                    span.span_id,
                    span.parent_span_id,
                    span.name,
                    span.kind,
                    span.start_time,
                    span.end_time,
                    span.duration_ms,
                    span.status,
                    span.status_message,
                    span.service,
                    span.environment,
                    span.release,
                    span.session_id,
                    span.user_id,
                    attributes.get(semconv.LLM_RESPONSE_MODEL) or attributes.get(semconv.LLM_MODEL),
                    int(attributes.get(semconv.LLM_INPUT_TOKENS) or 0),
                    int(attributes.get(semconv.LLM_OUTPUT_TOKENS) or 0),
                    float(attributes.get(semconv.COST_USD) or 0.0),
                    attributes.get(semconv.ERROR_CLASS),
                    json.dumps(attributes, default=str),
                    json.dumps(span.events or [], default=str),
                    now,
                )
            )
        with self._write_lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                self.conn.executemany(
                    """INSERT INTO spans (
                        trace_id, span_id, parent_span_id, name, kind, start_time,
                        end_time, duration_ms, status, status_message, service,
                        environment, release, session_id, user_id, model,
                        input_tokens, output_tokens, cost_usd, error_class,
                        attributes, events, ingested_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(trace_id, span_id) DO UPDATE SET
                        end_time=excluded.end_time,
                        duration_ms=excluded.duration_ms,
                        status=excluded.status,
                        status_message=excluded.status_message,
                        attributes=excluded.attributes,
                        events=excluded.events
                    """,
                    rows,
                )
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
        for trace_id in {span.trace_id for span in spans}:
            self.refresh_trace(trace_id)
        return len(rows)

    def refresh_trace(self, trace_id: str) -> TraceSummary | None:
        """Recompute a trace rollup and its dimension projection from spans."""
        spans = self.get_trace_spans(trace_id)
        if not spans:
            return None
        summary = summarize(spans)
        with self._write_lock:
            self.conn.execute(
                """INSERT INTO traces (
                    trace_id, root_name, service, environment, release, start_time,
                    end_time, duration_ms, span_count, error_count, llm_calls,
                    tool_calls, retriever_calls, input_tokens, output_tokens,
                    cost_usd, status, session_id, user_id, run_id, case_id,
                    models, dimensions, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    root_name=excluded.root_name, service=excluded.service,
                    environment=excluded.environment, release=excluded.release,
                    start_time=excluded.start_time, end_time=excluded.end_time,
                    duration_ms=excluded.duration_ms, span_count=excluded.span_count,
                    error_count=excluded.error_count, llm_calls=excluded.llm_calls,
                    tool_calls=excluded.tool_calls,
                    retriever_calls=excluded.retriever_calls,
                    input_tokens=excluded.input_tokens,
                    output_tokens=excluded.output_tokens, cost_usd=excluded.cost_usd,
                    status=excluded.status, session_id=excluded.session_id,
                    user_id=excluded.user_id, run_id=excluded.run_id,
                    case_id=excluded.case_id, models=excluded.models,
                    dimensions=excluded.dimensions, updated_at=excluded.updated_at
                """,
                (
                    summary.trace_id,
                    summary.root_name,
                    summary.service,
                    summary.environment,
                    summary.release,
                    summary.start_time,
                    summary.end_time,
                    summary.duration_ms,
                    summary.span_count,
                    summary.error_count,
                    summary.llm_calls,
                    summary.tool_calls,
                    summary.retriever_calls,
                    summary.input_tokens,
                    summary.output_tokens,
                    summary.cost_usd,
                    summary.status,
                    summary.session_id,
                    summary.user_id,
                    summary.run_id,
                    summary.case_id,
                    json.dumps(summary.models),
                    json.dumps(summary.dimensions, default=str),
                    time.time(),
                ),
            )
            self.conn.execute("DELETE FROM trace_dimensions WHERE trace_id = ?", (trace_id,))
            self.conn.executemany(
                "INSERT OR IGNORE INTO trace_dimensions(trace_id, key, value) VALUES (?,?,?)",
                [(trace_id, key, str(value)) for key, value in summary.dimensions.items()],
            )
        return summary

    def write_evals(self, results: Sequence[EvalResult]) -> int:
        if not results:
            return 0
        with self._write_lock:
            self.conn.executemany(
                """INSERT INTO evals (run_id, trace_id, case_id, scorer, score,
                       passed, label, explanation, metadata, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                [
                    (
                        result.run_id,
                        result.trace_id,
                        result.case_id,
                        result.scorer,
                        float(result.score),
                        1 if result.passed else 0,
                        result.label,
                        result.explanation,
                        json.dumps(result.metadata, default=str),
                        result.created_at,
                    )
                    for result in results
                ],
            )
        return len(results)

    def write_run(self, run: RunMeta) -> None:
        with self._write_lock:
            self.conn.execute(
                """INSERT INTO runs (run_id, suite, label, git_sha, branch,
                       created_at, case_count, metadata)
                   VALUES (?,?,?,?,?,?,?,?)
                   ON CONFLICT(run_id) DO UPDATE SET
                       suite=excluded.suite, label=excluded.label,
                       git_sha=excluded.git_sha, branch=excluded.branch,
                       case_count=excluded.case_count, metadata=excluded.metadata""",
                (
                    run.run_id,
                    run.suite,
                    run.label,
                    run.git_sha,
                    run.branch,
                    run.created_at,
                    run.case_count,
                    json.dumps(run.metadata, default=str),
                ),
            )

    # -- reads -------------------------------------------------------------
    def get_trace_spans(self, trace_id: str) -> list[Span]:
        rows = self.conn.execute(
            "SELECT * FROM spans WHERE trace_id = ? ORDER BY start_time", (trace_id,)
        ).fetchall()
        return [self._row_to_span(row) for row in rows]

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
        if row is None:
            return None
        spans = self.get_trace_spans(trace_id)
        evals = self.conn.execute("SELECT * FROM evals WHERE trace_id = ?", (trace_id,)).fetchall()
        return {
            "trace": self._row_to_trace(row).to_dict(),
            "spans": [span.to_dict() for span in spans],
            "evals": [dict(item) for item in evals],
        }

    def query_traces(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        service: str | None = None,
        environment: str | None = None,
        release: str | None = None,
        status: str | None = None,
        run_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        min_duration_ms: float | None = None,
        search: str | None = None,
        dimension: tuple[str, str] | None = None,
    ) -> list[TraceSummary]:
        """Filtered trace list. All filters are optional and AND-combined."""
        clauses: list[str] = []
        params: list[Any] = []
        if service:
            clauses.append("service = ?")
            params.append(service)
        if environment:
            clauses.append("environment = ?")
            params.append(environment)
        if release:
            clauses.append("release = ?")
            params.append(release)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if run_id:
            clauses.append("run_id = ?")
            params.append(run_id)
        if since is not None:
            clauses.append("start_time >= ?")
            params.append(since)
        if until is not None:
            clauses.append("start_time <= ?")
            params.append(until)
        if min_duration_ms is not None:
            clauses.append("duration_ms >= ?")
            params.append(min_duration_ms)
        if search:
            clauses.append("root_name LIKE ?")
            params.append(f"%{search}%")
        if dimension:
            clauses.append(
                "trace_id IN (SELECT trace_id FROM trace_dimensions WHERE key = ? AND value = ?)"
            )
            params.extend([dimension[0], dimension[1]])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(
            f"SELECT * FROM traces {where} ORDER BY start_time DESC LIMIT ? OFFSET ?",
            (*params, int(limit), int(offset)),
        ).fetchall()
        return [self._row_to_trace(row) for row in rows]

    def query_spans(
        self,
        *,
        kind: str | None = None,
        status: str | None = None,
        since: float | None = None,
        limit: int = 1000,
    ) -> list[Span]:
        clauses, params = [], []
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if since is not None:
            clauses.append("start_time >= ?")
            params.append(since)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(
            f"SELECT * FROM spans {where} ORDER BY start_time DESC LIMIT ?",
            (*params, int(limit)),
        ).fetchall()
        return [self._row_to_span(row) for row in rows]

    def eval_scores(self, run_id: str, scorer: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM evals WHERE run_id = ?"
        params: list[Any] = [run_id]
        if scorer:
            query += " AND scorer = ?"
            params.append(scorer)
        return [dict(row) for row in self.conn.execute(query, params).fetchall()]

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """SELECT r.*,
                      (SELECT COUNT(*) FROM evals e WHERE e.run_id = r.run_id) AS eval_count,
                      (SELECT AVG(score) FROM evals e WHERE e.run_id = r.run_id) AS mean_score,
                      (SELECT AVG(passed) FROM evals e WHERE e.run_id = r.run_id) AS pass_rate
               FROM runs r ORDER BY created_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def stats(self, since: float | None = None) -> dict[str, Any]:
        """Headline numbers for the dashboard's top strip."""
        params: tuple[Any, ...] = ()
        where = ""
        if since is not None:
            where = "WHERE start_time >= ?"
            params = (since,)
        row = self.conn.execute(
            f"""SELECT COUNT(*) AS traces,
                      COALESCE(SUM(cost_usd), 0) AS cost_usd,
                      COALESCE(SUM(input_tokens + output_tokens), 0) AS tokens,
                      COALESCE(SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END), 0) AS errors,
                      COALESCE(AVG(duration_ms), 0) AS mean_duration_ms,
                      COALESCE(SUM(llm_calls), 0) AS llm_calls
               FROM traces {where}""",
            params,
        ).fetchone()
        durations = [
            item[0]
            for item in self.conn.execute(
                f"SELECT duration_ms FROM traces {where}", params
            ).fetchall()
            if item[0] is not None
        ]
        from ..analysis.stats import percentile

        result = dict(row)
        result["p50_duration_ms"] = percentile(durations, 50)
        result["p95_duration_ms"] = percentile(durations, 95)
        result["error_rate"] = result["errors"] / result["traces"] if result["traces"] else 0.0
        result["models"] = [
            dict(item)
            for item in self.conn.execute(
                """SELECT model, COUNT(*) AS calls, SUM(cost_usd) AS cost_usd,
                          SUM(input_tokens + output_tokens) AS tokens
                   FROM spans WHERE model IS NOT NULL GROUP BY model
                   ORDER BY cost_usd DESC LIMIT 20"""
            ).fetchall()
        ]
        return result

    def timeseries(
        self, bucket_s: int = 3600, since: float | None = None
    ) -> list[dict[str, Any]]:
        """Bucketed traffic/cost/error series for the trend charts."""
        params: list[Any] = [bucket_s, bucket_s]
        where = ""
        if since is not None:
            where = "WHERE start_time >= ?"
            params.append(since)
        rows = self.conn.execute(
            f"""SELECT CAST(start_time / ? AS INTEGER) * ? AS bucket,
                       COUNT(*) AS traces,
                       SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) AS errors,
                       COALESCE(SUM(cost_usd), 0) AS cost_usd,
                       COALESCE(AVG(duration_ms), 0) AS mean_duration_ms
                FROM traces {where}
                GROUP BY bucket ORDER BY bucket""",
            params,
        ).fetchall()
        return [dict(row) for row in rows]

    def prune(self, older_than_days: float = 30.0) -> int:
        """Delete traces older than a retention window. Returns rows removed."""
        cutoff = time.time() - older_than_days * 86400
        with self._write_lock:
            trace_ids = [
                row[0]
                for row in self.conn.execute(
                    "SELECT trace_id FROM traces WHERE start_time < ?", (cutoff,)
                ).fetchall()
            ]
            for trace_id in trace_ids:
                self.conn.execute("DELETE FROM spans WHERE trace_id = ?", (trace_id,))
                self.conn.execute("DELETE FROM trace_dimensions WHERE trace_id = ?", (trace_id,))
                self.conn.execute("DELETE FROM traces WHERE trace_id = ?", (trace_id,))
        return len(trace_ids)

    def vacuum(self) -> None:
        self.conn.execute("VACUUM")

    # -- row mapping --------------------------------------------------------
    @staticmethod
    def _row_to_span(row: sqlite3.Row) -> Span:
        return Span(
            name=row["name"],
            kind=row["kind"],
            trace_id=row["trace_id"],
            span_id=row["span_id"],
            parent_span_id=row["parent_span_id"],
            start_time=row["start_time"],
            end_time=row["end_time"],
            status=row["status"],
            status_message=row["status_message"],
            attributes=_json_loads(row["attributes"], {}),
            events=_json_loads(row["events"], []),
            service=row["service"] or "unknown-service",
            environment=row["environment"] or "dev",
            release=row["release"] or "unknown",
            session_id=row["session_id"],
            user_id=row["user_id"],
        )

    @staticmethod
    def _row_to_trace(row: sqlite3.Row) -> TraceSummary:
        return TraceSummary(
            trace_id=row["trace_id"],
            root_name=row["root_name"] or "",
            service=row["service"] or "unknown-service",
            environment=row["environment"] or "dev",
            release=row["release"] or "unknown",
            start_time=row["start_time"] or 0.0,
            end_time=row["end_time"] or 0.0,
            duration_ms=row["duration_ms"] or 0.0,
            span_count=row["span_count"] or 0,
            error_count=row["error_count"] or 0,
            llm_calls=row["llm_calls"] or 0,
            tool_calls=row["tool_calls"] or 0,
            retriever_calls=row["retriever_calls"] or 0,
            input_tokens=row["input_tokens"] or 0,
            output_tokens=row["output_tokens"] or 0,
            cost_usd=row["cost_usd"] or 0.0,
            status=row["status"] or Status.OK,
            session_id=row["session_id"],
            user_id=row["user_id"],
            run_id=row["run_id"],
            case_id=row["case_id"],
            models=_json_loads(row["models"], []),
            dimensions=_json_loads(row["dimensions"], {}),
        )


def summarize(spans: Sequence[Span]) -> TraceSummary:
    """Build a :class:`TraceSummary` (including its dimension map) from spans.

    The dimension map is the trace-level projection of span attributes that the
    root-cause engine explains outcomes with. A dimension is included only if
    it is unambiguous for the trace: if two LLM spans used different models,
    the model dimension becomes ``"<mixed>"`` rather than silently picking one.
    """
    from ..core import semconv as sc

    spans = sorted(spans, key=lambda span: span.start_time)
    root = next((span for span in spans if span.is_root), spans[0])
    start = min(span.start_time for span in spans)
    end = max((span.end_time or span.start_time) for span in spans)
    totals = cost_mod.roll_up(spans)

    models = sorted(
        {
            str(span.get(sc.LLM_RESPONSE_MODEL) or span.get(sc.LLM_MODEL))
            for span in spans
            if span.get(sc.LLM_MODEL) or span.get(sc.LLM_RESPONSE_MODEL)
        }
    )

    dimensions: dict[str, Any] = {}
    for key in sc.CANDIDATE_DIMENSIONS:
        values = {
            str(span.get(key))
            for span in spans
            if span.get(key) is not None and str(span.get(key)) != ""
        }
        if len(values) == 1:
            dimensions[key] = values.pop()
        elif len(values) > 1:
            dimensions[key] = "<mixed>"

    # Structural dimensions: often the real explanation is shape, not config.
    dimensions["tracemind.shape.llm_calls"] = _bucket(totals["llm_calls"])
    dimensions["tracemind.shape.span_count"] = _bucket(len(spans))
    dimensions["tracemind.shape.retries"] = _bucket(
        sum(int(span.get(sc.RETRY_COUNT) or 0) for span in spans)
    )
    dimensions["tracemind.shape.input_tokens"] = _bucket(
        totals["input_tokens"], (0, 500, 2000, 8000, 32000)
    )
    tool_names = sorted(
        {str(span.get(sc.TOOL_NAME) or span.name) for span in spans if span.kind == SpanKind.TOOL}
    )
    if tool_names:
        dimensions["tracemind.shape.tools"] = ",".join(tool_names[:5])
    dimensions[sc.SERVICE_NAME] = root.service
    dimensions[sc.DEPLOYMENT_ENV] = root.environment
    dimensions[sc.SERVICE_VERSION] = root.release

    failing = [span for span in spans if span.failed]
    if failing:
        deepest = failing[0]
        dimensions["tracemind.failure.span"] = deepest.name
        dimensions["tracemind.failure.kind"] = deepest.kind
        error_class = deepest.get(sc.ERROR_CLASS)
        if error_class:
            dimensions[sc.ERROR_CLASS] = str(error_class)

    run_id = next((span.get(sc.RUN_ID) for span in spans if span.get(sc.RUN_ID)), None)
    case_id = next((span.get(sc.CASE_ID) for span in spans if span.get(sc.CASE_ID)), None)

    return TraceSummary(
        trace_id=root.trace_id,
        root_name=root.name,
        service=root.service,
        environment=root.environment,
        release=root.release,
        start_time=start,
        end_time=end,
        duration_ms=(end - start) * 1000.0,
        span_count=len(spans),
        error_count=len(failing),
        llm_calls=sum(1 for span in spans if span.kind == SpanKind.LLM),
        tool_calls=sum(1 for span in spans if span.kind == SpanKind.TOOL),
        retriever_calls=sum(1 for span in spans if span.kind == SpanKind.RETRIEVER),
        input_tokens=totals["input_tokens"],
        output_tokens=totals["output_tokens"],
        cost_usd=totals["cost_usd"],
        status=Status.ERROR if failing else Status.OK,
        session_id=next((span.session_id for span in spans if span.session_id), None),
        user_id=next((span.user_id for span in spans if span.user_id), None),
        run_id=str(run_id) if run_id else None,
        case_id=str(case_id) if case_id else None,
        models=models,
        dimensions=dimensions,
    )


def _bucket(value: float, edges: tuple[float, ...] = (0, 1, 2, 4, 8, 16, 32)) -> str:
    """Map a count to an ordinal bucket label, so it can act as a dimension."""
    previous = None
    for edge in edges:
        if value <= edge:
            return f"<={edge:g}" if previous is None else f"{previous:g}-{edge:g}"
        previous = edge
    return f">{edges[-1]:g}"
