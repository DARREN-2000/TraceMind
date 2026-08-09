"""Payload redaction and truncation.

LLM observability is the highest-risk telemetry a company ships, because the
payloads are raw user text. TraceMind redacts *before* the span leaves the
process, so secrets never reach the wire, the disk, or the dashboard.

Design rules:

* Fail open on telemetry, never on the caller. A redaction bug must not raise
  into a request path, so every entry point is wrapped.
* Deny-list of high-precision patterns plus an opt-in key deny-list. Regex PII
  detection is best-effort by nature, so the policy is explicit about it.
* Redaction is recorded on the span (``tracemind.redacted.fields``) so an
  operator can tell "there was no secret" from "we removed a secret".
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from re import Pattern
from typing import Any

from . import semconv

MASK = "[redacted]"

# High-precision patterns only. Anything ambiguous belongs in a user-supplied
# pattern, not in the default policy, to keep false positives near zero.
DEFAULT_PATTERNS: dict[str, Pattern[str]] = {
    "email": re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+\b"),
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "slack_token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "bearer": re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}"),
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}

#: Attribute keys that are dropped entirely, whatever their value.
DEFAULT_DENY_KEYS: frozenset[str] = frozenset(
    {
        "authorization",
        "api_key",
        "apikey",
        "password",
        "secret",
        "token",
        "access_token",
        "refresh_token",
        "cookie",
        "set-cookie",
        "x-api-key",
    }
)


@dataclass
class RedactionPolicy:
    """How payloads are sanitized before export.

    Attributes:
        enabled: master switch; ``False`` disables all pattern matching.
        capture_payloads: when ``False``, prompt/completion text is dropped
            entirely and replaced with a length + hash. This is the setting
            regulated deployments actually ship with.
        max_value_chars: per-attribute truncation budget.
        patterns: named regexes applied to every string value.
        deny_keys: attribute keys (case-insensitive, matched on the last
            dotted segment too) that are dropped.
        allow_keys: keys exempted from pattern redaction, e.g. an id column
            that legitimately looks like a token.
    """

    enabled: bool = True
    capture_payloads: bool = True
    max_value_chars: int = 4000
    patterns: dict[str, Pattern[str]] = field(default_factory=lambda: dict(DEFAULT_PATTERNS))
    deny_keys: frozenset[str] = DEFAULT_DENY_KEYS
    allow_keys: frozenset[str] = frozenset()

    @classmethod
    def strict(cls) -> RedactionPolicy:
        """No payload capture at all: metrics, structure and metadata only."""
        return cls(enabled=True, capture_payloads=False, max_value_chars=512)

    @classmethod
    def off(cls) -> RedactionPolicy:
        """Local development only. Never use against production traffic."""
        return cls(enabled=False, capture_payloads=True, max_value_chars=100_000)

    def add_pattern(self, name: str, pattern: str) -> RedactionPolicy:
        self.patterns[name] = re.compile(pattern)
        return self


def _denied(key: str, policy: RedactionPolicy) -> bool:
    lowered = key.lower()
    if lowered in policy.deny_keys:
        return True
    return lowered.rsplit(".", 1)[-1] in policy.deny_keys


def redact_text(text: str, policy: RedactionPolicy) -> tuple[str, list[str]]:
    """Return ``(clean_text, matched_pattern_names)``."""
    if not policy.enabled or not text:
        return text, []
    hits: list[str] = []
    for name, pattern in policy.patterns.items():
        text, count = pattern.subn(MASK, text)
        if count:
            hits.append(name)
    return text, hits


def _fingerprint(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:16]


def _scrub(value: Any, policy: RedactionPolicy, hits: set[str], depth: int = 0) -> Any:
    if depth > 6:
        return "[depth-limit]"
    if isinstance(value, str):
        clean, matched = redact_text(value, policy)
        hits.update(matched)
        if len(clean) > policy.max_value_chars:
            clean = (
                clean[: policy.max_value_chars]
                + f"...[+{len(clean) - policy.max_value_chars} chars]"
            )
            hits.add("truncated")
        return clean
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            skey = str(key)
            if _denied(skey, policy):
                hits.add(f"key:{skey.lower()}")
                continue
            out[skey] = _scrub(item, policy, hits, depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [_scrub(item, policy, hits, depth + 1) for item in value[:200]]
    return value


def apply(attributes: dict[str, Any], policy: RedactionPolicy) -> dict[str, Any]:
    """Sanitize a span attribute map. Never raises."""
    try:
        return _apply(attributes, policy)
    except Exception:  # pragma: no cover - telemetry must not break callers
        return {"tracemind.redaction.error": True}


def _apply(attributes: dict[str, Any], policy: RedactionPolicy) -> dict[str, Any]:
    out: dict[str, Any] = {}
    hits: set[str] = set()
    for key, value in attributes.items():
        if _denied(key, policy):
            hits.add(f"key:{key.lower()}")
            continue
        if key in semconv.PAYLOAD_KEYS and not policy.capture_payloads:
            text = value if isinstance(value, str) else repr(value)
            out[f"{key}.length"] = len(text)
            out[f"{key}.sha256_16"] = _fingerprint(text)
            hits.add(f"payload:{key}")
            continue
        if key in policy.allow_keys:
            out[key] = value
            continue
        out[key] = _scrub(value, policy, hits)
    if hits:
        out[semconv.REDACTED_FIELDS] = sorted(hits)
    return out


def redact_spans(spans: Iterable[Any], policy: RedactionPolicy) -> None:
    """Redact spans in place (used by exporters and the ingest boundary)."""
    for span in spans:
        span.attributes = apply(span.attributes, policy)
        for event in span.events:
            event["attributes"] = apply(event.get("attributes") or {}, policy)
