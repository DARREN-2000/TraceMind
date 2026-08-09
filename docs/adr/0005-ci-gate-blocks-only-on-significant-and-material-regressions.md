# ADR-0005: The CI gate blocks only on significant AND material regressions

- **Status**: accepted
- **Date**: 2026-07-25

## Context

An eval gate in CI has exactly two ways to fail, and both are fatal to it:

1. **Too sensitive.** LLM evals are noisy. If the gate blocks whenever the pass rate dips, it will
   block on sampling noise within a week, someone will add `continue-on-error: true`, and the gate
   is now decoration that also wastes CI minutes.
2. **Too lax.** If the thresholds are loose enough never to fire, the gate provides no signal and
   people stop reading it.

The usual implementation - "fail if pass rate drops below 0.9" - is both at once: it fires on noise
near the boundary and is silent about a 5% degradation that starts at 0.99.

## Decision

The gate blocks only when a regression is **both**:

- **statistically significant** (p < 0.05 on the appropriate test for that metric), and
- **materially large** (beyond an explicit configured floor: 3% pass rate, 2% mean score, 25% p95
  latency, 20% cost, 2 points of error rate).

A change that is significant but small is reported as a warning with an explicit "not blocking"
note. A change that is large but not significant is reported as a warning too, usually alongside
"you have 12 cases, this could easily be noise".

Additionally:

- runs with fewer than `min_cases` results are never allowed to block a merge,
- runs whose dataset fingerprints differ are rejected outright, because comparing quality across an
  edited eval set is meaningless and is the most common way an LLM pull request lies,
- the verdict renders as markdown for a PR comment, including the reasons it did *not* block.

## Consequences

**Good.** The gate stays enabled, which is the only property that matters. When it fires, it is
worth reading, and the reason names the metric, the effect size and the p-value.

**Bad.** Genuine small regressions accumulate below the floor. Three consecutive 2% drops pass
individually and cost 6% in total. The mitigation is comparing against a fixed release baseline
rather than the previous commit, which the gate supports but does not enforce.
