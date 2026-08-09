<div align="center">

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/hero.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/readme/hero.svg">
    <img alt="TraceMind Hero Banner" src="docs/assets/readme/hero.svg" width="100%">
  </picture>

  <h1>TraceMind</h1>
  <p><b>The Root-Cause Engine for LLM and Agent Systems</b></p>

  <p>
    <a href="https://github.com/DARREN-2000/TraceMind/actions/workflows/ci.yml">
      <img src="https://github.com/DARREN-2000/TraceMind/actions/workflows/ci.yml/badge.svg" alt="CI/CD Status">
    </a>
    <a href="https://github.com/DARREN-2000/TraceMind/releases">
      <img src="https://img.shields.io/github/v/release/DARREN-2000/TraceMind" alt="Latest Release">
    </a>
    <a href="LICENSE">
      <img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License">
    </a>
    <img src="https://img.shields.io/badge/python-3.10%2B-4c8dff.svg" alt="Python 3.10+">
    <img src="https://img.shields.io/badge/runtime%20dependencies-0-4c8dff.svg" alt="No Dependencies">
  </p>

  <p>
    <a href="#-quickstart">Quick Start</a> •
    <a href="#-architecture">Architecture</a> •
    <a href="#-features">Features</a> •
    <a href="https://darren-2000.github.io/TraceMind/playground.html">Live Playground</a> •
    <a href="docs/">Documentation</a>
  </p>
</div>

---

## ⚡ What is TraceMind?

Every LLM observability product on the market is a **trace viewer with a search box**. They are
good at storing spans and bad at the only question anyone actually asks at 2am:

> *Error rate tripled after this morning's deploy. What changed, and how sure are you?*

Today that question is answered by a human scrolling through traces, eyeballing a dashboard, and
forming a hypothesis they cannot test. The data to answer it statistically is already sitting in
the span store. Nobody uses it.

TraceMind does. It treats root-cause analysis as a **hypothesis-testing problem over span
attributes**, and it is deliberately built to be *falsifiable*: it will tell you when the data
cannot support a conclusion instead of producing a confident-sounding guess.

<div align="center">
<img src="docs/assets/readme/rootcause.svg" width="100%" alt="tracemind rootcause ranking gpt-4o-mini as the top explanation with p=2.0e-06, then collapsing 38 failures into 5 clusters">
</div>

---

## 🚀 Quickstart

```bash
git clone https://github.com/DARREN-2000/TraceMind && cd TraceMind
python3 -m tracemind.cli demo --reset      # 600 realistic traces with a planted regression
python3 -m tracemind.cli rootcause --outcome error
python3 -m tracemind.cli drift 2026.7.2 2026.7.3
python3 -m tracemind.cli serve             # dashboard + OTLP collector on :4318
```

No pip install, no Docker, no Postgres, no collector, no account. Python 3.10+ and the standard
library. The demo is a synthetic support agent with a regression planted in it; the point is that
you can check TraceMind's answer against ground truth.

### Instrumenting your own code

```python
import tracemind

tracemind.configure(service="support-agent", release="2026.7.3", exporter="sqlite")

with tracemind.span("agent.answer_question", kind="agent"):
    docs = retrieve(question)  # your code
    tracemind.record_llm(
        model="gpt-4o-mini",
        prompt=question,
        completion=answer,
        input_tokens=1180,
        output_tokens=210,
        prompt_version="7",
    )
```

Already on OpenTelemetry? Point your existing OTLP/HTTP exporter at
`http://localhost:4318/v1/traces`. TraceMind speaks OTLP and reads the GenAI semantic conventions,
so you do not have to adopt its SDK to try it.

## What makes it different

### 1. A root-cause engine, not a dashboard

```
$ tracemind rootcause --outcome error

38/600 traces affected (6.3% baseline). Ranked explanations:
  1. gen_ai.request.model=gpt-4o-mini: 16.8% vs 4.2% baseline (4.00x more likely),
     covers 45% of affected traces, n=101, p=2e-06
     confounded with: gen_ai.response.model=gpt-4o-mini, tracemind.prompt.version=7
  2. tracemind.shape.input_tokens=2000-8000: 12.5% vs 4.1% baseline (3.06x more likely),
     covers 53% of affected traces, n=160, p=0.00018
  3. service.version=2026.7.3: 9.6% vs 4.2% baseline (2.32x more likely),
     covers 61% of affected traces, n=239, p=0.0071

Where failures originate (deepest failing span, not the parent):
     9x  tool.parse_json    kind=tool   error=parse
     6x  tool.parse_json    kind=tool   error=context_length
```

Every candidate slice of traffic is tested with a two-proportion z-test, corrected for multiple
comparisons with Benjamini-Hochberg, and given a Wilson confidence interval. Ranking blends effect
size, coverage, confidence and support, because a slice with a 40x lift over 6 traces is a lead,
not an answer.

**Three things it refuses to do**, each of which is how this kind of feature normally goes wrong:

| Failure mode | What TraceMind does |
|---|---|
| Circular explanations - `failure.span=tool.parse_json` "explains" errors at 100% because it only exists on failures | Outcome-derived dimensions are excluded from testing and reported separately as span blame |
| Survivorship bias - a trace that dies early has fewer spans, so `span_count=2-4` gets a spectacular lift | Dimensions that a failure *truncates* are excluded for failure outcomes; only pre-request dimensions compete |
| False confidence - 20 dimensions x 8 values = 160 tests, so p<0.05 finds "causes" in pure noise | BH correction across all tests; a dedicated test asserts **zero** significant hypotheses on 500 traces where failures are independent of every dimension |

When model and prompt version shipped together, TraceMind says so (`confounded with:`) instead of
picking one and sounding sure. Observational data cannot separate them, and pretending otherwise
is how teams roll back the wrong thing.

### 2. Deterministic replay and counterfactual re-run

Record a trace, replay it offline against the recorded LLM and tool responses, then change one
thing and see what moves:

```python
from tracemind.replay import replay, Mutation

diff = replay(store, trace_id, my_agent, Mutation(model="gpt-4o"), live_llm=call_openai)
print(diff.summary())  # changed=True  similarity=0.41  1 live call  cost -$0.0031
```

`replay_many` answers the question a prompt fix actually needs answered: *of the 38 traces that
failed last week, how many would this change have fixed, and how many would it break?*

### 3. A CI gate that can be trusted with a merge button

<div align="center">
<img src="docs/assets/readme/gate.svg" width="100%" alt="CI gate blocking a pull request because faithfulness dropped 0.12 with p=0.004 over 120 cases">
</div>

```bash
tracemind gate --baseline run-20260731-a3f1 --candidate run-20260801-9c2d
```

Exits non-zero **only** when a regression is both statistically significant *and* larger than a
configured floor. A gate that blocks on noise gets disabled in week two; a gate that never blocks
is decoration. The policy is explicit and version-controlled:

```json
{ "max_pass_rate_drop": 0.03, "max_p95_latency_increase": 0.25,
  "max_cost_increase": 0.20, "min_effect": 0.05, "min_cases": 20 }
```

It also refuses to compare runs whose dataset fingerprints differ, because "quality improved" after
someone edited the eval set is the most common lie in an LLM PR.

### 4. Drift analysis that checks the traffic before blaming the model

```
$ tracemind drift 2026.7.2 2026.7.3

  error_rate       0.04155 -> 0.09623   +131.6%  p=0.0071  REGRESSION
  cost_usd        0.009143 -> 0.005242   -42.7%  p=0       improvement
  p95_duration_ms     3641 ->     3671    +0.8%  p=0.599   no change

input drift: inputs changed: tracemind.prompt.version (42% of traffic moved between values);
  gen_ai.request.model (42% of traffic moved) - rule the traffic change out before blaming the model
```

Half of all "the model got worse" incidents are really "the traffic changed". PSI over token
distributions and total-variation distance over categorical dimensions separate the two.

### 5. Tail-based sampling: keep the traces that matter

Head sampling at 10% throws away 90% of your incidents. TraceMind decides **after** the trace
finishes: keep 100% of errors, slow traces and expensive traces, plus a base-rate sample of
everything else for a valid control group. Root-cause analysis needs both the numerator and an
honest denominator.

### 6. Zero dependencies, one file, no lock-in

The entire runtime is the Python standard library. Storage is one SQLite file you can `scp`, open
in any SQLite browser, or delete. The tracer is safe by construction: every export path swallows
its own exceptions, because an observability library that can crash the application it observes is
worse than no observability at all.

### 7. A query language that refuses to lie to you

<div align="center">
<img src="docs/assets/readme/tql.svg" width="100%" alt="TQL query with an English explanation, and a misspelled field returning an error with a suggestion">
</div>

```bash
python3 -m tracemind.cli search 'error:true cost>0.001 order:cost limit:5'
# 35 trace(s) match: traces where error:True and cost>0.001, ordered by cost, limit 5
```

TQL compiles to parameterised SQL, so a value can never become executable. Every query explains
itself back to you in English before you trust the number. Most importantly, a typo is an **error**,
not an empty result set:

```
$ curl '.../api/search?q=modle:gpt-4o'
HTTP 400 {"error": "unknown field 'modle'; did you mean 'model'?"}
```

Silently returning zero rows for a misspelled field is how observability tools convince engineers a
problem has gone away. See [ADR-0009](docs/adr/0009-trace-query-language.md).

### 8. Failure clustering: 38 errors are usually 8 problems

<div align="center">
<img src="docs/assets/readme/clusters.svg" width="100%" alt="38 individual failures animating into 8 distinct clusters ranked by size">
</div>

```
$ tracemind clusters

38 failures collapse into 8 distinct problem(s); 0 started inside the recent window

[GROWING] tool.parse_json: JSONDecodeError: Expecting value: line 1 column 1:
          9 failures (24% of all failures), $0.0135 wasted
          1 -> 8 occurrences between window halves (8.0x)

[fading]  tool.run_sql: HTTP 503 from upstream service:
          5 failures (13% of all failures), $0.0452 wasted
          4 -> 1 occurrences between window halves
```

Each cluster is labelled **growing**, **steady** or **fading** by comparing the two halves of the
window, because a problem that is decaying on its own and a problem that has multiplied eightfold
since lunch need different responses, and a flat count cannot tell them apart. Wasted spend is
attributed per cluster so the ranking can be read as a bill.

Error messages are format strings with holes, so they are normalised lexically (numbers, uuids,
paths, quoted strings masked) rather than embedded. That means no model dependency, no vector index,
and a cluster id that still resolves when someone pastes it into a ticket three weeks later.
Clusters are bucketed by call site as well as message, because *where* a failure happened is part of
*what* the failure is. See [ADR-0008](docs/adr/0008-lexical-failure-clustering.md).

### 9. Session analytics that say "unknown" when they mean unknown

```
321 sessions, 1.9 turns on average; 25 (8%) show a struggle signal
rephrase rate: unknown (input text captured for 147 of 321 sessions)
```

Struggle, abandonment and rephrasing are measured per session. When payload capture is off, the
rephrase signal reports `null` and the dashboard renders **unknown** rather than `0`. During
development this exact code reported a confident 54% rephrase rate by comparing root span names; a
signal you cannot measure has to report unknown, not "yes".

### 10. Alerting on change, not on thresholds

Static thresholds are either noisy or asleep. Rules compare a window against its own baseline, and
a rule with too little data refuses to guess:

```
[ ok ] error-rate-regression: 4 trace(s) in the window, needs 30; too few to say anything
```

Every triggered alert arrives with ranked root-cause hypotheses and the failure clusters behind it,
so the page contains the diagnosis rather than just the symptom. Sinks (console, file, webhook,
Slack) can never raise into the caller. See
[ADR-0010](docs/adr/0010-alerting-on-change-not-thresholds.md).

### 11. Provider adapters that wrap, never monkeypatch

```python
from tracemind import integrations

client = integrations.instrument(OpenAI())  # or Anthropic(), or litellm
```

OpenAI, Anthropic and LiteLLM are supported. The adapters wrap the client you hand them instead of
patching the module globally, streaming is measured properly including time to first token, and
Anthropic cache reads and cache writes are recorded separately because they bill differently.
LiteLLM's own `response_cost` wins over the local price table when present.

Recording is best effort; returning the response never is. A malformed provider response loses
telemetry, not your call.

### 12. Prometheus and live tail, without adding a broker

`GET /metrics` exposes traces, spans, spend, error rate and p95 to the Grafana and Alertmanager
stack you already run, so LLM cost sits next to the rest of the estate. `GET /api/stream` is
server-sent events polled from SQLite once a second. Neither needs Redis, Kafka or a sidecar. See
[ADR-0011](docs/adr/0011-prometheus-and-sse-without-a-broker.md).

## Architecture

<div align="center">
<img src="docs/assets/readme/pipeline.svg" width="100%" alt="Data flow from SDK through tail sampler and SQLite store into the analysis kernel and out to CLI, API and CI gate">
</div>

Each layer is usable alone:

| Layer | Package | What it owns |
|---|---|---|
| **Core** | `tracemind/core` | Span model, ID generation, semantic conventions, redaction |
| **SDK** | `tracemind/sdk` | Tracer, context propagation, processors, exporters, tail sampling |
| **Store** | `tracemind/store` | SQLite schema, idempotent writes, trace rollups, retention |
| **Analysis** | `tracemind/analysis` | Statistics kernel, root cause, drift, cost attribution |
| **Query** | `tracemind/query` | TQL parser and compiler to parameterised SQL |
| **Alerts** | `tracemind/alerts` | Baseline rules, cooldown state, delivery sinks |
| **Product** | `evals`, `replay`, `server`, `dashboard`, `cli` | Everything a user touches |

The statistics kernel (`analysis/stats.py`) implements Mann-Whitney U, two-proportion z-tests,
bootstrap confidence intervals, Benjamini-Hochberg, Cliff's delta, Wilson intervals, PSI and CUSUM
from scratch. Not to avoid SciPy for sport, but because this is the numerical core of the product
and it is worth owning, testing and explaining. See
[ADR-0002](docs/adr/0002-statistics-in-the-standard-library.md).

## How it compares

LangSmith, Langfuse, Arize Phoenix and Braintrust are mature products with hosted UIs, team
features and integrations that this project does not try to match. The difference is what the tool
does with the spans **after** it stores them:

| | Typical LLM observability tool | TraceMind |
|---|---|---|
| Core question answered | "what happened in this trace?" | "which dimension explains the failures, and how sure are we?" |
| Regression detection | thresholds and eyeballed charts | two-proportion z-test with BH correction |
| Confounded variables | ranked as separate causes | reported as inseparable |
| Misspelled query field | zero results | error with a suggestion |
| Grouping failures | by exact message or by embedding | lexical normalisation, no model, stable ids |
| Unmeasurable signal | reported as `0` | reported as `unknown` |
| Sampling | usually head-based | tail-based, keeps every error |
| Setup | account, collector, or Docker Compose | `git clone`, stdlib only |
| Storage | hosted, or Postgres plus a queue | one SQLite file |
| Runtime dependencies | dozens | zero |

Where TraceMind is genuinely behind: no hosted multi-tenant service, no RBAC, no prompt management
UI, and a deliberately plain dashboard. Those are product surface, not analysis, and they are the
honest reason a team might still pick a commercial vendor.

## CI regression gate

```yaml
- name: LLM regression gate
  run: |
    python -m tracemind.cli eval --target app.agent:answer --dataset evals/golden.jsonl \
      --scorers exact_match,json_valid,no_error --run-id ${{ github.sha }}
    python -m tracemind.cli gate --baseline ${{ github.event.pull_request.base.sha }} \
      --candidate ${{ github.sha }} --markdown >> $GITHUB_STEP_SUMMARY
```

## Testing

```bash
python3 -m unittest discover -s tests    # 309 tests, no test dependencies
```

The suite is written to *attack* the product's central claim rather than confirm it:

- **Planted cause** - 400 traces where one model carries 45% of failures against a 1% baseline; the
  engine must rank it first, with p<0.001, lift>3 and coverage>0.8.
- **No false cause** - 500 traces where failures are independent of every dimension; the engine
  must report **zero** significant hypotheses.
- **False-positive rate control** - 200 null comparisons through the statistics kernel, asserting
  the significant fraction stays under 12%.
- **Confounding** - two dimensions that ship together must be reported as inseparable, not ranked.
- **Span blame** - failures must be attributed to `tool.parse_json`, not to the root span that
  merely contains it.
- **Concurrency** - 4 threads x 20 traces through the store; 8 threads through the tracer's context
  propagation.

Six real bugs in this codebase were found by these tests, including an inverted sign in Cliff's
delta and an error classifier that silently labelled timeouts as `unknown`. That is the point of
writing them this way.

## Documentation

| | |
|---|---|
| [Live site and playground](https://darren-2000.github.io/TraceMind/) | Landing page plus the browser playground running the real kernel |
| [Design decisions (11 ADRs)](docs/adr) | Why SQLite, why stdlib statistics, why lexical clustering, why no broker |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Module boundaries and data flow in detail |
| [examples/](examples) | Three runnable end-to-end scripts |
| [deploy/](deploy) | Container and single-box deployment notes |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development setup and test conventions |
| [SECURITY.md](SECURITY.md) | Redaction model and disclosure policy |

The site in `docs/` is a zero-build static site. To regenerate the playground data from the real
engine after changing the analysis code:

```bash
python3 -m tracemind.cli --db /tmp/pg.db demo --reset
python3 scripts/build_site.py /tmp/pg.db
```

CI runs the test suite before every deploy, so the playground cannot drift from the library.

## Status and honest limitations

- Root-cause analysis is **observational**. It ranks associations with explicit confounding
  warnings; it does not run experiments and cannot prove causation. An A/B test can.
- SQLite comfortably handles millions of spans on one box. Beyond that you want columnar storage;
  the store interface is narrow enough to swap ([ADR-0003](docs/adr/0003-sqlite-as-the-default-store.md)).
- The LLM-judge scorer is supported but treated with suspicion: single-sample judges have enough
  variance to flip a CI gate, so self-consistency sampling and instability warnings are built in.
- Counterfactual replay is only as good as the cassette. Uncovered calls are counted and reported
  rather than silently faked.
- The playground needs to download a Python runtime to your browser. If that is blocked, it falls
  back to precomputed results from the same engine and says so in the badge.

## License

Apache 2.0.
