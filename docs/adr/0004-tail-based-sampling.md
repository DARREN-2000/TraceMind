# ADR-0004: Tail-based sampling

- **Status**: accepted
- **Date**: 2026-07-23

## Context

LLM traces are expensive to store: prompts and completions are large, and a single agent run can
produce dozens of spans. The standard mitigation is head sampling - decide at the root span,
typically keep 10%.

Head sampling is actively hostile to root-cause analysis. Errors are rare, which is precisely why
they matter, and a 10% head sample throws away 90% of them. Worse, it throws them away *at random*,
so the surviving sample cannot even be used to estimate the error rate reliably in small slices.

## Decision

Sample at the tail. `TailSamplingProcessor` buffers spans by trace ID until the root span ends,
then applies a policy: keep 100% of traces that errored, exceeded a latency threshold, exceeded a
cost threshold, carry a marked attribute, or belong to a watched session; plus a configurable base
rate of everything else. The reason is written to `tracemind.sampling.reason`.

The base-rate sample is not optional. Root-cause analysis compares a slice against everything else;
without a random sample of successful traces there is no denominator and every hypothesis test is
meaningless.

## Consequences

**Good.** Every incident is retained at full fidelity while bulk successful traffic is reduced by
an order of magnitude. Analysis stays statistically valid because the control group is a genuine
random sample with a known rate.

**Bad.** Traces must be buffered until they complete, which costs memory proportional to in-flight
traces and adds latency to export. Long-running agent traces sit in the buffer, and a trace whose
root span never ends is evicted on a timeout and shipped incomplete rather than held forever.

**Note.** Rates must be corrected for when computing absolute volumes from a sampled store. The
sampling reason is recorded on every span specifically so that correction is possible after the
fact rather than guessed at.
