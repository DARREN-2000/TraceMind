# ADR 0010: Alert on change against a baseline, not on static thresholds

## Status

Accepted.

## Context

"Page me when the error rate exceeds 5%" is the standard alerting primitive.
For LLM systems it fails in both directions.

A service that normally runs at 6% errors (retries, content filters, flaky
tools) pages continuously and gets muted within a week. A service that
normally runs at 0.1% and jumps to 4% has quadrupled its failures and stays
silent. The threshold encodes an assumption about normal that nobody knows at
configuration time and that changes with every model swap.

## Decision

Every rule compares a **current window** against a **baseline window** of the
same duration immediately before it, and may require both a relative change
and an absolute floor.

The four default rules:

| Rule | Metric | Fires when | Severity |
| --- | --- | --- | --- |
| `error-rate-regression` | error rate | above 5% **and** up 50% vs baseline | critical |
| `latency-regression` | p95 latency | up 40% vs baseline | warning |
| `cost-spike` | cost per trace | up 100% vs baseline | warning |
| `new-failure-mode` | new clusters | a failure cluster appears that did not exist before | critical |

## Consequences

**The conjunction is the design.** Relative change alone fires on 0.1% -> 0.3%,
which is a tripling of nothing. An absolute floor alone fires forever on a
service whose normal is 6%. Requiring both means the alert says "this is bad
*and* this is new", which is the only combination worth interrupting someone
for.

**Silence is a feature, and it is tested.** The largest test in the alerting
suite plants 400 traces of stable 2% traffic and asserts that *nothing* fires.
Anyone can write a rule that triggers; the engineering is in not triggering.

**Below `min_samples`, report uncertainty rather than guess.** Four traces in
an hour cannot support a claim about error rates. The rule returns
`4 trace(s) in the window, needs 30; too few to say anything` instead of
either firing or silently passing. A quiet alert and a blind alert look
identical from the outside, and confusing them erodes trust in the whole
system.

**Non-firing rules are still reported.** `/api/alerts` returns all four rules
with their current values and an explanation of why each stayed quiet. "Healthy"
and "the collector is broken" must be distinguishable.

**Every alert carries its own root cause.** When a rule fires it runs the
root-cause engine over the window and attaches the ranked hypotheses and any
new failure clusters. The notification says which model, release or dimension
is implicated, not just that a number moved. An alert that only reports a
number makes the recipient start the investigation from zero.

**Cooldown state lives in SQLite, not memory.** Alerting typically runs from
cron, so an in-process cooldown would never apply - each run would start fresh
and re-notify. State is keyed `alerts.last_fired` in the `meta` table, and
there is a test that closes the store, reopens it and asserts the repeat is
still suppressed.

**A sink that fails never breaks the caller.** A bad webhook returns a failure
entry in the delivery report; it does not raise. The same principle as the SDK:
observability that can take down the thing it observes is worse than none.

**What this does not do.** No seasonality model, no anomaly detection, no
forecasting. A day-over-day or week-over-week baseline would handle traffic
cycles better than the adjacent window, and that is the obvious next step; it
was left out because it needs more history than a new install has, and a
seasonal model fitted on two days of data is a random number generator with
good manners.
