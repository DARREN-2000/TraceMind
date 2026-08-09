"""Identifier generation.

IDs are hex strings compatible with the W3C Trace Context / OpenTelemetry wire
format: 16-byte trace ids and 8-byte span ids. This keeps TraceMind traces
interoperable with any OTel collector without a translation layer.
"""

from __future__ import annotations

import os
import re

_TRACE_RE = re.compile(r"^[0-9a-f]{32}$")
_SPAN_RE = re.compile(r"^[0-9a-f]{16}$")

INVALID_TRACE_ID = "0" * 32
INVALID_SPAN_ID = "0" * 16


def new_trace_id() -> str:
    """Return a random 128-bit trace id as 32 lowercase hex chars."""
    while True:
        value = os.urandom(16).hex()
        if value != INVALID_TRACE_ID:
            return value


def new_span_id() -> str:
    """Return a random 64-bit span id as 16 lowercase hex chars."""
    while True:
        value = os.urandom(8).hex()
        if value != INVALID_SPAN_ID:
            return value


def is_trace_id(value: object) -> bool:
    return isinstance(value, str) and bool(_TRACE_RE.match(value))


def is_span_id(value: object) -> bool:
    return isinstance(value, str) and bool(_SPAN_RE.match(value))


def format_traceparent(trace_id: str, span_id: str, sampled: bool = True) -> str:
    """Serialize a W3C ``traceparent`` header."""
    flags = "01" if sampled else "00"
    return f"00-{trace_id}-{span_id}-{flags}"


def parse_traceparent(header: str) -> tuple[str, str, bool] | None:
    """Parse a W3C ``traceparent`` header into ``(trace_id, span_id, sampled)``.

    Returns ``None`` when the header is malformed, so callers can fall back to
    starting a fresh trace instead of raising into user request paths.
    """
    if not isinstance(header, str):
        return None
    parts = header.strip().split("-")
    if len(parts) < 4:
        return None
    _version, trace_id, span_id, flags = parts[0], parts[1], parts[2], parts[3]
    if not is_trace_id(trace_id) or not is_span_id(span_id):
        return None
    try:
        sampled = bool(int(flags, 16) & 0x01)
    except ValueError:
        return None
    return trace_id, span_id, sampled
