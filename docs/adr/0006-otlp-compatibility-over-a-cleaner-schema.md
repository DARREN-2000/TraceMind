# ADR-0006: OTLP compatibility over a cleaner schema

- **Status**: accepted
- **Date**: 2026-07-26

## Context

A purpose-built schema for LLM traces would be cleaner than OpenTelemetry's. OTel's span kind enum
(client/server/internal/producer/consumer) carries no information about whether a span is an LLM
call, the GenAI semantic conventions are still stabilizing, and attribute values arrive as tagged
unions (`{"intValue": "1200"}`) that must be unwrapped.

But most teams that need this tool already emit OTel spans. Asking them to re-instrument is asking
for a migration project, and the tool loses before it is evaluated.

## Decision

Accept OTLP/HTTP JSON at `/v1/traces` and adopt the GenAI semantic conventions as the primary
vocabulary. Where OTel has no name, use a `tracemind.*` key and document it in `semconv.py`.

Span kind is **inferred from attributes**, not from the OTel enum: a span carrying
`gen_ai.request.model` is an LLM span regardless of what the enum says, because the enum answers a
different question and is useless for cost and root-cause analysis.

The conversion path is written defensively - malformed payloads yield zero spans rather than an
exception, since an ingest endpoint is a place strangers send bytes.

## Consequences

**Good.** Existing OTel users can point an exporter at TraceMind and get root-cause analysis in a
minute, with no code change. Users are never locked in; spans can be forwarded onward.

**Bad.** The internal model carries OTel's warts, including string-encoded 64-bit nanosecond
timestamps and dotted attribute keys with no type safety. The GenAI conventions are still moving,
so `semconv.py` will need maintenance as they settle.
