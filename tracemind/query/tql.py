"""TQL - a tiny query language for traces.

Why this exists: the dashboards of every competing tool make you assemble a
filter by clicking six dropdowns, and the resulting state is not shareable,
not diffable, and not scriptable. An incident is a chat message that says
"look at this", so the filter has to be a string you can paste.

    error:true model:gpt-4o cost>0.01 last:24h
    release:2026.7.3 dim:retrieval.top_k=15 order:cost limit:20
    slow:p95 name:checkout "connection reset"

Design rules:

* **Never silently ignore a token.** A typo must be an error with a suggestion,
  not an empty result set that the user reads as "no problems today".
* **Compile to parameterized SQL.** No user text is ever interpolated.
* **Everything is AND.** Boolean algebra in a filter box is a language project;
  the 5% of queries that need OR can use ``in:`` lists or SQL.
"""

from __future__ import annotations

import difflib
import re
import shlex
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Condition", "TqlError", "TqlQuery", "compile_query", "explain", "parse", "search"]


class TqlError(ValueError):
    """Raised for a query the user can fix by editing the text."""


# field -> (sql column, type). "virtual" fields are handled explicitly below.
_COLUMNS: dict[str, tuple[str, str]] = {
    "service": ("t.service", "text"),
    "env": ("t.environment", "text"),
    "environment": ("t.environment", "text"),
    "release": ("t.release", "text"),
    "version": ("t.release", "text"),
    "status": ("t.status", "text"),
    "session": ("t.session_id", "text"),
    "user": ("t.user_id", "text"),
    "run": ("t.run_id", "text"),
    "case": ("t.case_id", "text"),
    "name": ("t.root_name", "like"),
    "duration": ("t.duration_ms", "number"),
    "duration_ms": ("t.duration_ms", "number"),
    "cost": ("t.cost_usd", "number"),
    "tokens": ("(t.input_tokens + t.output_tokens)", "number"),
    "input_tokens": ("t.input_tokens", "number"),
    "output_tokens": ("t.output_tokens", "number"),
    "spans": ("t.span_count", "number"),
    "errors": ("t.error_count", "number"),
    "llm_calls": ("t.llm_calls", "number"),
    "tool_calls": ("t.tool_calls", "number"),
    "retriever_calls": ("t.retriever_calls", "number"),
}

_VIRTUAL = {
    "error",  # error:true / error:false
    "model",  # matches any model used in the trace
    "span",  # trace contains a span with this name
    "error_class",  # trace contains a span with this error class
    "tool",  # trace called this tool
    "dim",  # dim:key=value against the indexed dimension table
    "text",  # free text over root name and error messages
    "last",  # relative time window
    "since",
    "until",
    "order",
    "limit",
    "offset",
    "scored",  # scored:<0.5 - traces whose eval score is below a bound
}

_ORDERABLE = {
    "time": "t.start_time DESC",
    "recent": "t.start_time DESC",
    "oldest": "t.start_time ASC",
    "duration": "t.duration_ms DESC",
    "slowest": "t.duration_ms DESC",
    "cost": "t.cost_usd DESC",
    "expensive": "t.cost_usd DESC",
    "tokens": "(t.input_tokens + t.output_tokens) DESC",
    "spans": "t.span_count DESC",
}

_OPS = (">=", "<=", "!=", ">", "<", "=", ":")
_TRUE = {"true", "yes", "1", "on"}
_FALSE = {"false", "no", "0", "off"}
_DURATION = re.compile(r"^(\d+(?:\.\d+)?)([smhdw])$")
_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0}


def _suggest(word: str, options: Sequence[str]) -> str:
    close = difflib.get_close_matches(word, list(options), n=1, cutoff=0.6)
    return f"; did you mean '{close[0]}'?" if close else ""


def _as_number(field_name: str, raw: str) -> float:
    """Accept 1500, 1.5s, 250ms, $0.01 and 12k - people type all of these."""
    text = raw.strip().lstrip("$")
    match = _DURATION.match(text)
    if match and field_name.startswith("duration"):
        return float(match.group(1)) * _UNITS[match.group(2)] * 1000.0
    if text.endswith("ms"):
        return float(text[:-2])
    if text.endswith(("k", "K")):
        return float(text[:-1]) * 1_000
    if text.endswith(("m", "M")) and field_name != "duration":
        return float(text[:-1]) * 1_000_000
    try:
        return float(text)
    except ValueError as exc:
        raise TqlError(f"'{raw}' is not a number for field '{field_name}'") from exc


def _as_seconds(raw: str) -> float:
    match = _DURATION.match(raw.strip())
    if not match:
        raise TqlError(f"'{raw}' is not a time window; use forms like 30m, 24h, 7d")
    return float(match.group(1)) * _UNITS[match.group(2)]


def _as_timestamp(raw: str) -> float:
    """Absolute ISO-ish timestamp, epoch seconds, or a relative window."""
    text = raw.strip()
    if _DURATION.match(text):
        return time.time() - _as_seconds(text)
    try:
        return float(text)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return time.mktime(time.strptime(text, fmt))
        except ValueError:
            continue
    raise TqlError(f"'{raw}' is not a timestamp; use 2026-07-31, epoch seconds, or 24h")


@dataclass
class Condition:
    field: str
    op: str
    value: Any
    sql: str = ""
    params: tuple[Any, ...] = ()

    def describe(self) -> str:
        return f"{self.field}{self.op}{self.value}"


@dataclass
class TqlQuery:
    """A parsed query: conditions plus presentation options."""

    text: str = ""
    conditions: list[Condition] = field(default_factory=list)
    order_by: str = "t.start_time DESC"
    order_name: str = "time"
    limit: int = 50
    offset: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "conditions": [condition.describe() for condition in self.conditions],
            "order": self.order_name,
            "limit": self.limit,
            "offset": self.offset,
        }


def _split(token: str) -> tuple[str, str, str]:
    """Split 'cost>0.01' into ('cost', '>', '0.01').

    The *earliest* operator wins, with the longest match breaking ties. Scanning
    operators in declaration order instead would split ``dim:top_k=15`` on the
    ``=``, which is the kind of bug that turns a query language into a support
    burden.
    """
    best: tuple[int, str] | None = None
    for op in _OPS:
        index = token.find(op)
        if index <= 0:
            continue
        if best is None or index < best[0] or (index == best[0] and len(op) > len(best[1])):
            best = (index, op)
    if best is None:
        return "", "", token
    index, op = best
    return token[:index], op, token[index + len(op) :]


def _comparison(column: str, op: str, value: Any) -> str:
    sql_op = {":": "=", "=": "=", "!=": "!=", ">": ">", ">=": ">=", "<": "<", "<=": "<="}[op]
    return f"{column} {sql_op} ?"


def parse(query: str) -> TqlQuery:
    """Parse a TQL string. Raises :class:`TqlError` with an actionable message."""
    parsed = TqlQuery(text=query.strip())
    try:
        tokens = shlex.split(query)
    except ValueError:
        # An apostrophe is not a syntax error. People type "what's broken" and
        # paste values containing quotes; refusing the whole query for that is
        # the behaviour that makes a search box feel hostile. Fall back to a
        # whitespace split and treat the quote as an ordinary character.
        tokens = [token.strip("\"'") or token for token in query.split()]

    free_text: list[str] = []

    for token in tokens:
        if not token:
            continue
        name, op, value = _split(token)
        name = name.lower()

        if not name:
            free_text.append(value)
            continue

        if name.startswith("dim."):
            key, value_text = name[4:], value
            parsed.conditions.append(
                Condition(
                    name,
                    op,
                    value_text,
                    "t.trace_id IN (SELECT trace_id FROM trace_dimensions WHERE key = ? AND value = ?)",
                    (key, value_text),
                )
            )
            continue

        if name == "dim":
            if "=" not in value:
                raise TqlError("dim: needs key=value, for example dim:retrieval.top_k=15")
            key, _, value_text = value.partition("=")
            parsed.conditions.append(
                Condition(
                    f"dim.{key}",
                    "=",
                    value_text,
                    "t.trace_id IN (SELECT trace_id FROM trace_dimensions WHERE key = ? AND value = ?)",
                    (key, value_text),
                )
            )
            continue

        if name in _COLUMNS:
            column, kind = _COLUMNS[name]
            if kind == "number":
                number = _as_number(name, value)
                parsed.conditions.append(
                    Condition(name, op, number, _comparison(column, op, number), (number,))
                )
            elif kind == "like" and op == ":":
                parsed.conditions.append(
                    Condition(name, op, value, f"{column} LIKE ?", (f"%{value}%",))
                )
            else:
                parsed.conditions.append(
                    Condition(name, op, value, _comparison(column, op, value), (value,))
                )
            continue

        if name == "error":
            lowered = value.lower()
            if lowered in _TRUE:
                parsed.conditions.append(Condition(name, op, True, "t.status = ?", ("error",)))
            elif lowered in _FALSE:
                parsed.conditions.append(Condition(name, op, False, "t.status != ?", ("error",)))
            else:
                raise TqlError(f"error: expects true or false, got '{value}'")
            continue

        if name == "model":
            parsed.conditions.append(
                Condition(
                    name,
                    op,
                    value,
                    "t.trace_id IN (SELECT trace_id FROM spans WHERE model = ?)",
                    (value,),
                )
            )
            continue

        if name in ("span", "tool"):
            kind_clause = " AND kind = 'tool'" if name == "tool" else ""
            parsed.conditions.append(
                Condition(
                    name,
                    op,
                    value,
                    f"t.trace_id IN (SELECT trace_id FROM spans WHERE name LIKE ?{kind_clause})",
                    (f"%{value}%",),
                )
            )
            continue

        if name in ("error_class", "errorclass", "class"):
            parsed.conditions.append(
                Condition(
                    "error_class",
                    op,
                    value,
                    "t.trace_id IN (SELECT trace_id FROM spans WHERE error_class = ?)",
                    (value,),
                )
            )
            continue

        if name == "text":
            free_text.append(value)
            continue

        if name == "scored":
            number = _as_number(name, value)
            sql_op = {":": "<=", "=": "=", "!=": "!=", ">": ">", ">=": ">=", "<": "<", "<=": "<="}[
                op
            ]
            parsed.conditions.append(
                Condition(
                    name,
                    op,
                    number,
                    "t.trace_id IN (SELECT trace_id FROM evals GROUP BY trace_id "
                    f"HAVING AVG(score) {sql_op} ?)",
                    (number,),
                )
            )
            continue

        if name in ("last", "since"):
            cutoff = _as_timestamp(value) if name == "since" else time.time() - _as_seconds(value)
            parsed.conditions.append(Condition(name, op, value, "t.start_time >= ?", (cutoff,)))
            continue

        if name == "until":
            cutoff = _as_timestamp(value)
            parsed.conditions.append(Condition(name, op, value, "t.start_time <= ?", (cutoff,)))
            continue

        if name == "order":
            key = value.lower()
            if key not in _ORDERABLE:
                raise TqlError(
                    f"cannot order by '{value}'"
                    + _suggest(key, sorted(_ORDERABLE))
                    + f"; options: {', '.join(sorted(_ORDERABLE))}"
                )
            parsed.order_by = _ORDERABLE[key]
            parsed.order_name = key
            continue

        if name in ("limit", "offset"):
            try:
                number = int(float(value))
            except ValueError as exc:
                raise TqlError(f"{name}: expects a whole number, got '{value}'") from exc
            if number < 0:
                raise TqlError(f"{name}: must not be negative")
            if name == "limit":
                parsed.limit = min(number, 10_000)
            else:
                parsed.offset = number
            continue

        known = sorted(set(_COLUMNS) | _VIRTUAL)
        raise TqlError(f"unknown field '{name}'{_suggest(name, known)}")

    if free_text:
        for term in free_text:
            like = f"%{term}%"
            parsed.conditions.append(
                Condition(
                    "text",
                    ":",
                    term,
                    "(t.root_name LIKE ? OR t.trace_id IN (SELECT trace_id FROM spans "
                    "WHERE status_message LIKE ? OR name LIKE ?))",
                    (like, like, like),
                )
            )

    return parsed


def compile_query(query: str | TqlQuery) -> tuple[str, list[Any], TqlQuery]:
    """Compile TQL to parameterized SQL against the ``traces`` table."""
    parsed = query if isinstance(query, TqlQuery) else parse(query)
    params: list[Any] = []
    clauses: list[str] = []
    for condition in parsed.conditions:
        clauses.append(condition.sql)
        params.extend(condition.params)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT t.* FROM traces t {where} ORDER BY {parsed.order_by} LIMIT ? OFFSET ?"
    params.extend([parsed.limit, parsed.offset])
    return sql, params, parsed


def search(store: Any, query: str | TqlQuery) -> dict[str, Any]:
    """Run a TQL query against a :class:`~tracemind.store.store.TraceStore`."""
    sql, params, parsed = compile_query(query)
    rows = store.conn.execute(sql, params).fetchall()
    traces = [store._row_to_trace(row).to_dict() for row in rows]

    count_sql, count_params, _ = compile_query(parsed)
    inner = count_sql.rsplit(" ORDER BY ", 1)[0].replace(
        "SELECT t.* FROM", "SELECT COUNT(*) FROM", 1
    )
    total = store.conn.execute(inner, count_params[: len(count_params) - 2]).fetchone()[0]

    return {
        "query": parsed.to_dict(),
        "matched": int(total),
        "returned": len(traces),
        "traces": traces,
    }


def explain(query: str | TqlQuery) -> str:
    """Human-readable restatement, so a shared query is self-documenting."""
    parsed = query if isinstance(query, TqlQuery) else parse(query)
    if not parsed.conditions:
        return f"all traces, newest first, limit {parsed.limit}"
    parts = [condition.describe() for condition in parsed.conditions]
    return (
        "traces where "
        + " and ".join(parts)
        + f", ordered by {parsed.order_name}, limit {parsed.limit}"
    )
