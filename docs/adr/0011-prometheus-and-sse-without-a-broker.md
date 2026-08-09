# ADR 0011: Prometheus scrape and SSE polling, with no message broker

## Status

Accepted.

## Context

Two requirements arrived together: teams want LLM cost and failure rate on the
Grafana dashboard they already have, and they want the TraceMind dashboard to
update as traces land rather than on refresh.

The reflexive architecture is Redis or Kafka in the middle: producers publish,
the API subscribes, websockets fan out. That would add the first mandatory
service dependency to a project whose defining constraint is zero runtime
dependencies.

## Decision

**`GET /metrics`** exposes Prometheus text format: traces, spans, tokens and
cost as counters; error rate, p95 latency, and last-hour traffic and spend as
gauges.

**`GET /api/stream`** is Server-Sent Events over the existing HTTP server,
backed by a poll of the store on a configurable interval (default 1s).

No broker, no websockets, no async framework.

## Consequences

**Polling is the right call at this scale, not a compromise.** The writer is
SQLite and the reader is a handful of dashboard tabs. A 1s poll is one indexed
query against a WAL-mode database - microseconds. A broker would add an
operational dependency, a delivery-semantics problem and a second source of
truth, to save an amount of work that does not register. The complexity budget
is better spent on analysis, which is what makes this tool worth running.

**SSE over websockets.** The data flows one way. SSE is plain HTTP, so it
survives proxies and load balancers unchanged, reconnects automatically in the
browser, and needs no protocol upgrade or extra library. Websockets would buy
bidirectionality that nothing here uses.

**A deliberately small metric set.** Not a histogram of everything. This
endpoint exists so an existing Alertmanager can watch LLM spend and failure
rate next to the rest of the estate. Deep analysis stays in TraceMind, where
the trace context lives - exporting 40 series would invite people to
reconstruct root-cause analysis in PromQL, badly.

**Counters are lifetime totals; gauges are windowed.** `tracemind_cost_usd_total`
is cumulative so `rate()` works correctly across restarts, while
`tracemind_error_rate` is a one-hour window because a lifetime error rate is
useless the moment the service has been up for a month.

**`/metrics` reads span counts directly.** An earlier version pulled them from
`store.stats()`, which has no `spans` key, so the endpoint emitted
`tracemind_spans_total 0` forever - a metric that is present, plausible and
wrong, which is worse than a missing one. It is now a `COUNT(*)` and is
asserted in the server tests.

**`/api/stream` is bounded.** It accepts `max_events` and an `errors=1` filter
and terminates cleanly, so a forgotten browser tab cannot hold a thread open
forever. `tracemind tail` consumes the same endpoint from the terminal.

**Where this breaks.** Many concurrent stream subscribers against a
thread-per-request HTTP server would exhaust threads, and at that point the
right answer is a real ASGI server and a broker. That is a scale this
architecture explicitly does not target; the single-binary, zero-dependency
deployment is the product.
