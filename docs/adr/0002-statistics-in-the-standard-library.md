# ADR-0002: Implement the statistics kernel in the standard library

- **Status**: accepted
- **Date**: 2026-07-21

## Context

The analysis layer needs Mann-Whitney U, two-proportion z-tests, bootstrap confidence intervals,
Benjamini-Hochberg correction, Cliff's delta, Wilson intervals, PSI and CUSUM. SciPy provides all
of them, is well tested, and is one line in a requirements file.

SciPy also costs roughly 100MB installed, pulls NumPy, and turns "drop this into your agent" into a
build decision - especially in Lambda-style deployments and locked-down enterprise environments,
which is exactly where LLM applications tend to live.

## Decision

Implement the statistics kernel from scratch in `analysis/stats.py` using only `math`, `random` and
`statistics`. Around 300 lines. Every function documents its assumptions, its approximation, and
the conditions under which it becomes unreliable.

## Consequences

**Good.** Zero runtime dependencies: `python3 -m tracemind.cli demo` works on a fresh machine with
nothing installed. The numerical core is readable and reviewable rather than a black box. Being
forced to write the tie-corrected normal approximation by hand surfaced exactly the kind of bug
this decision risks - the sign of Cliff's delta was inverted, and the test suite caught it.

**Bad.** These are approximations. The Mann-Whitney normal approximation is unreliable below about
20 samples per group, so the code warns instead of pretending. Bootstrap resampling in pure Python
is slower than a vectorized implementation; at 1000 resamples over 600 traces it is milliseconds,
but it would not survive a 100x increase without moving to NumPy.

**Mitigation.** A test computes 200 null comparisons and asserts the false-positive rate stays
under 12%, which is the property that actually matters and the one a library import would not have
verified either.
