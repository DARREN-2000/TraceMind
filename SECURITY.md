# Security Policy

## Supported Versions

We currently provide security updates for the following versions of TraceMind:

| Version | Supported          |
| ------- | ------------------ |
| 1.0.x   | :white_check_mark: |
| < 1.0   | :x:                |

## Reporting a Vulnerability

Security is a top priority for TraceMind, especially given its role handling potentially sensitive prompt and trace data.

If you discover a security vulnerability in TraceMind, please **DO NOT** disclose it publicly by creating a GitHub issue.
Instead, please report it via email to `security@tracemind.ai` or via a direct message to the maintainers, or by opening a private GitHub security advisory.

### What to include in your report:
- A clear description of the vulnerability.
- Steps to reproduce the issue.
- Potential impact (e.g., data exfiltration, bypass redaction).
- If possible, a suggested fix or mitigation.

### Our Response Process:
1. We will acknowledge receipt of your vulnerability report within 48 hours.
2. We will investigate and verify the vulnerability.
3. If confirmed, we will develop a patch and issue a security advisory on GitHub (CVE if appropriate).
4. We will credit you for the discovery in the advisory, unless you prefer to remain anonymous.

## Threat Model

TraceMind is designed to run inside your application process and on your infrastructure. It does
not phone home, has no telemetry of its own, and makes no outbound network calls unless you
configure the HTTP exporter.

The main risk it manages is the one every LLM observability tool has: **prompts contain whatever
users typed**, which means personal data, credentials pasted by mistake, and whole customer records
pulled in by a retrieval step.

## Controls

| Control | Behaviour |
|---|---|
| In-process redaction | Runs in `end_span`, before any processor or exporter sees the span |
| Pattern scrubbing | Emails, phone numbers, card-shaped numbers, IBANs, JWTs, API-key prefixes, IP addresses |
| Deny-list keys | `authorization`, `set-cookie`, `x-api-key` and similar are dropped, matched case-insensitively on the full key and its last dotted segment |
| Strict mode | `RedactionPolicy.strict()` stores no payloads at all, only length and a SHA-256 prefix, so identical prompts still group and prompt changes are still detectable |
| Fail closed | The redactor never raises; on internal failure it drops the attributes and sets `tracemind.redaction.error` |
| Auditability | Removed field names are recorded in `tracemind.redacted.fields` |
| Transport auth | The collector supports a bearer token via `--api-key` or `TRACEMIND_API_KEY`; `/healthz` stays open for probes |

See [ADR-0007](docs/adr/0007-redaction-before-export-fails-closed.md) for the reasoning and the
known limits.

## Known limits

- Regex redaction has false negatives. Unstructured personal data in free text is not detected. If
  your prompts may contain regulated data, use strict mode rather than trusting the patterns.
- The collector binds to `127.0.0.1` by default. If you bind it to `0.0.0.0`, set an API key and
  put it behind TLS; the stdlib server does not terminate TLS itself.
- The database file is not encrypted at rest. Use filesystem or volume encryption.
- Dashboard responses set `Access-Control-Allow-Origin: *` for local development convenience.
  Restrict this at your reverse proxy for any shared deployment.
