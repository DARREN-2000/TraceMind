# ADR-0003: SQLite as the default store

- **Status**: accepted
- **Date**: 2026-07-22

## Context

Trace storage is normally a Postgres or ClickHouse deployment behind a collector. That is the right
answer at fleet scale and the wrong answer for the first hour, which is the hour that decides
whether a tool gets adopted. Competing products require an account or a docker-compose stack before
showing a single trace.

## Decision

One SQLite file is the default and only built-in store. WAL journaling, `synchronous=NORMAL`,
thread-local connections with a write lock, 30 second busy timeout, and idempotent upserts keyed on
`(trace_id, span_id)`.

Per-trace rollups (`traces`, `trace_dimensions`) are computed on write rather than at query time,
because the analysis layer reads those facts orders of magnitude more often than it writes them.

## Consequences

**Good.** No infrastructure. The database is a file you can copy, attach to a bug report, inspect
with any SQLite browser, or delete. WAL means the dashboard can read while the collector writes.
Write idempotency makes OTLP retries and duplicate batches free.

**Bad.** Single-writer. Concurrent writers serialize on the write lock, which is fine for one
service and wrong for a fleet. There is no retention or compaction beyond the explicit `prune`
command. Analytical scans are row-oriented, so past a few million spans a columnar engine wins by a
large margin.

**Escape hatch.** The store surface is deliberately narrow (write_spans, query_traces, query_spans,
get_trace_spans, stats, timeseries, eval reads/writes, prune). Swapping in DuckDB or ClickHouse is
an implementation of that interface, not a rewrite of the analysis layer.
