# Architecture

This document explains how TraceMind is put together and, more importantly, why. If you only read
one section, read [The analysis kernel](#4-the-analysis-kernel). Everything else is plumbing that
exists to feed it clean data.

## Design constraints

These were fixed before any code was written, and every decision below follows from them.

1. **The library must never break the application it observes.** Observability code runs inside the
   request path. If it raises, retries, or blocks, it has caused an outage in order to report one.
   Every export path swallows its own exceptions and the queue is bounded and drops on overflow.
2. **A user must reach a real answer in under a minute, offline.** No account, no collector, no
   database server, no install step. This rules out every architecture that starts with "first,
   deploy the collector".
3. **Every statistical claim must be falsifiable.** If the engine says "the model caused this", a
   test must exist that plants a known cause and checks the engine finds it, and another that
   plants no cause and checks the engine stays quiet.
4. **Compatibility beats elegance at the boundary.** OTLP ingest and OTel GenAI semantic
   conventions are supported even where a cleaner schema exists, because adoption cost is the
   binding constraint, not schema beauty.

## Layers

```
core --> sdk --> store --> analysis --> {cli, server+dashboard, evals, replay}
```

Dependencies only point right. `core` imports nothing but the standard library, `analysis` knows
nothing about HTTP, and the dashboard knows nothing about SQLite.

### 1. Core (`tracemind/core`)

`model.py` defines `Span`, `TraceSummary`, `EvalResult`, `RunMeta` and two tree utilities
(`span_tree`, `critical_path`). Spans are plain dataclasses with a dict of attributes rather than a
typed schema, because instrumentation must never fail on an unexpected key.

`semconv.py` is the vocabulary: OTel GenAI names (`gen_ai.request.model`,
`gen_ai.usage.input_tokens`) where they exist, `tracemind.*` where they do not. It also declares
`CANDIDATE_DIMENSIONS`, the attributes the root-cause engine is allowed to test. That list is a
deliberate chokepoint: an engine that tests every attribute it has ever seen will eventually report
that `user.id=8f21ab` causes failures.

`redact.py` runs before anything leaves the process. It is written on the assumption that it will
be handed hostile input, so it never raises; on internal failure it emits
`tracemind.redaction.error` and drops the payload rather than leaking it. Strict mode replaces
values with a length and a SHA-256 prefix, which preserves the ability to group identical prompts
without storing any of them.

### 2. SDK (`tracemind/sdk`)

Context propagation uses `contextvars`, so it is correct across async/await, threads and
`asyncio.gather` without the caller passing anything around. `tracer.span()` is a context manager,
`@observe` is a decorator that handles both sync and async functions, and both restore the parent
context even when the body raises.

**Processors** decide when spans leave:

- `SimpleSpanProcessor` - synchronous, for tests and scripts.
- `BatchSpanProcessor` - background thread, bounded queue, size- and time-triggered flush, atexit
  drain. The queue drops on overflow **by design**: unbounded memory growth in a telemetry buffer
  is a production incident, while a dropped span is a gap in a chart.
- `TailSamplingProcessor` - buffers a trace until its root ends, then decides. See ADR-0004.

**Exporters** decide where: memory, console, JSONL, SQLite, OTLP/HTTP, callback, or several at
once. `exporter_from_env()` makes the chain configurable by environment variable so instrumentation
code never contains a deployment decision.

### 3. Store (`tracemind/store`)

One SQLite file, WAL mode, `synchronous=NORMAL`, thread-local connections, a write lock around
mutations, and a 30 second busy timeout. Writes are idempotent on `(trace_id, span_id)`, which is
what makes retrying an OTLP batch safe.

The important design detail is the **trace rollup**. Analysis queries need per-trace facts
(duration, cost, token totals, models used, error class, structural shape) thousands of times;
recomputing them from spans on every query is what makes trace tooling feel slow. `refresh_trace`
computes them once on write into `traces` and `trace_dimensions`, so root-cause analysis over 600
traces is a single indexed scan. `summarize()` derives the structural dimensions
(`tracemind.shape.*`) that let the engine test hypotheses like "traces with 2000-8000 input tokens
fail more" without any user configuration.

### 4. The analysis kernel

#### `stats.py`

Mann-Whitney U with a normal approximation and tie correction, two-proportion z-test, bootstrap
difference in p95, Benjamini-Hochberg, Cliff's delta, Wilson score intervals, PSI, CUSUM, and a
sample-size calculator. Around 300 lines, no dependencies, each function documented with what it
assumes and when it lies.

Latency distributions are heavy-tailed and multi-modal (cache hit vs miss, short vs long context),
so a t-test on means is the wrong tool and will happily report significance on a bimodal shift that
means nothing. Everything here is non-parametric or bootstrap-based.

#### `rootcause.py`

The algorithm:

1. Define the outcome as a predicate over traces: error, slow (p95 threshold), expensive, or a
   score threshold.
2. Bucket every trace by each candidate dimension value, giving a 2x2 contingency table per slice.
3. Drop slices below `min_support`, and drop dimensions that are circular or truncation-biased
   (below).
4. Two-proportion z-test per slice, then Benjamini-Hochberg across all tests at FDR 5%.
5. Wilson interval on each slice's outcome rate.
6. Deduplicate: slices whose affected-trace sets overlap with Jaccard >= 0.85 are the same
   phenomenon. The strongest survives, the rest are recorded as `confounded_with`.
7. Score `0.40*effect + 0.35*coverage + 0.15*confidence + 0.10*support`, with a 0.35x penalty for
   non-significant slices, and rank.
8. Attribute blame to the **deepest failing span**, not the root, so `agent.answer_question` is
   never reported as the cause of a `tool.parse_json` failure.

Two classes of dimension are excluded for failure outcomes, and getting this wrong is what makes
naive implementations of this feature useless:

- **Outcome-derived** (`tracemind.failure.*`, `tracemind.error.*`): these only exist on traces that
  already failed, so they score 100% with infinite lift and always win. They describe the failure;
  they do not explain it.
- **Truncation-biased** (`shape.span_count`, `shape.llm_calls`, `shape.tools`, `shape.retries`): a
  trace that dies in its second span has a small span count *because* it failed. Testing these
  measures survivorship. Input-shaped dimensions - token count, top_k, model, prompt version,
  release - are known before the request runs and stay in the running.

Removing these two classes is the difference between the demo report leading with the tautology
`failure.span=agent.answer_question (999x lift)` and leading with the planted true cause
`gen_ai.request.model=gpt-4o-mini (4.0x, p=2e-06)`.

#### `drift.py`

Compares two populations (releases, environments, eval runs) metric by metric with the appropriate
test per metric type, corrects across metrics, and separates *regression* from *significant but
tiny* using a relative-effect floor. `input_drift` checks PSI over token distributions and total
variation distance over categorical dimensions first, because if the traffic moved, the metric
comparison is measuring the traffic.

#### `cost.py`

A built-in price table with model-name normalization (`gpt-4o-2024-08-06` -> `gpt-4o`), overridable
from a JSON file. Reported provider cost always wins over an estimate, estimates are labelled as
such via `tracemind.cost.source`, and unpriced calls are counted rather than silently zeroed. A
"$0.00" spend chart caused by an unrecognized model name is worse than no chart.

### 5. Product surfaces

- **`evals/`** - datasets with content fingerprints, ten built-in scorers, a concurrent runner that
  traces every case (so an eval failure is debuggable as a trace), and the CI gate.
- **`replay/`** - cassettes built from recorded spans, keyed by `(kind, name)` with occurrence
  ordering so repeated calls in an agent loop replay correctly. Mutations mark which calls must go
  live; everything else is served from the recording, and coverage is reported.
- **`server/`** - `ThreadingHTTPServer` from the standard library: OTLP ingest, a JSON API, optional
  bearer-token auth, and the dashboard.
- **`dashboard/`** - one HTML file, no build step, no CDN, no framework. Served from disk by the
  collector and fully functional offline.

## Concurrency model

| Component | Model | Failure behaviour |
|---|---|---|
| Tracer context | `contextvars` | Parent restored on exception |
| Batch processor | one background thread, bounded queue | Drops oldest on overflow, counted in `stats()` |
| Store writes | thread-local connections + write lock, WAL | 30s busy timeout, then raises to caller |
| Eval runner | thread pool, configurable concurrency | Per-case exceptions captured as results |
| HTTP server | `ThreadingHTTPServer`, daemon threads | Per-request try/except returns 4xx/5xx |

## What I would change at 100x scale

Honest limits, roughly in the order they would bite:

1. **Storage.** SQLite handles millions of spans on one box; past that, root-cause scans want
   columnar storage (DuckDB, ClickHouse). The store interface is nine methods wide precisely so
   this is a swap and not a rewrite.
2. **Ingest.** The stdlib HTTP server is fine for a team and wrong for a fleet. The write path is
   already idempotent, so putting a queue in front changes nothing above it.
3. **Analysis.** Bucketing is O(traces x dimensions) in Python. At tens of millions of traces this
   becomes a pre-aggregation problem: maintain the contingency counts incrementally on write.
4. **Causal inference.** The current engine is observational and says so. The next honest step is
   not a bigger model, it is propensity-score stratification on the confounded dimensions, and past
   that, actual online experiments.
