# ADR-0007: Redaction happens before export and fails closed

- **Status**: accepted
- **Date**: 2026-07-27

## Context

LLM traces contain prompts, and prompts contain whatever the user typed: names, addresses, account
numbers, API keys pasted by mistake, and entire customer records injected by a RAG step. This is
the single largest reason LLM observability tools fail security review.

Redacting server-side is too late. Once the payload has crossed the network it exists in a log, a
load balancer buffer, or an error report somewhere.

## Decision

Redaction runs in-process in `end_span`, before the span reaches any processor or exporter.

- Pattern-based scrubbing for emails, phone numbers, credit card numbers (Luhn-shaped),
  IBANs, JWTs, API-key prefixes and IP addresses.
- Deny-list keys (`authorization`, `set-cookie`, `x-api-key`, and their last dotted segment,
  case-insensitively) are dropped entirely.
- **Strict mode** drops payloads and keeps only `<key>.length` and `<key>.sha256_16`, which
  preserves the ability to group identical prompts and detect a prompt change without storing any
  content.
- Redacted field names are recorded in `tracemind.redacted.fields`, so a reader can tell the
  difference between "this field was empty" and "this field was removed".

The redactor **never raises**. On internal failure it returns `{"tracemind.redaction.error": True}`
and drops the attributes rather than passing them through.

## Consequences

**Good.** Fails closed: a bug in the redactor loses telemetry instead of leaking data. Strict mode
makes the tool deployable in environments where prompt content may not leave the process at all,
without losing prompt-change detection.

**Bad.** Regex redaction has both false positives (an order number that looks like a card number is
mangled) and false negatives (unstructured PII in free text is not detected). Redaction costs CPU
on every span in the request path, mitigated by a value-length cap and list truncation. Strict mode
makes debugging harder by design - you can see that the prompt changed, not what it said.
