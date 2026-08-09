# ADR-0001: Root cause as hypothesis testing, not summarization

- **Status**: accepted
- **Date**: 2026-07-20

## Context

The obvious way to build an "AI root cause" feature in 2026 is to select the failing traces, paste
them into a large model, and print the summary. It demos beautifully. It is also unfalsifiable:
the output is fluent whether or not the data contains a signal, it changes between runs, it cannot
express uncertainty in a way anyone can check, and it will confidently name a cause when failures
are uniformly random.

The data needed to answer the question properly is already structured. A trace either failed or it
did not; it either used `gpt-4o-mini` or it did not. That is a 2x2 contingency table, and
statistics has known how to test it for a century.

## Decision

Root-cause analysis is implemented as statistical hypothesis testing over span attributes:

- one two-proportion z-test per (dimension, value) slice,
- Benjamini-Hochberg correction across all slices at FDR 5%,
- Wilson score intervals on every reported rate,
- Jaccard-based deduplication that reports confounded dimensions instead of choosing between them,
- a composite rank over effect, coverage, confidence and support.

No LLM is in the root-cause path. An LLM is optional at the edges (the `LLMJudge` scorer), where
its output is scored and its instability is measured.

## Consequences

**Good.** Output is deterministic and reproducible. "No significant hypothesis" is a real, useful
answer the system can give. Every number is checkable by hand. The engine can be tested against
planted ground truth, and it is: one suite plants a cause and demands the engine find it, another
plants no cause and demands silence.

**Bad.** It only finds causes expressible as an attribute slice. A regression caused by something
nobody instrumented is invisible - the engine will correctly report that nothing explains it, which
is honest but unsatisfying. It also requires enough traffic: below roughly 200 traces the sample
size warning fires and rankings are leads rather than conclusions.

**Accepted risk.** The output is less immediately impressive than a paragraph of confident English.
That is the trade being made deliberately: this tool is used at 2am by someone deciding whether to
roll back, and a wrong confident answer costs more than an honest "the data cannot separate these
two changes".
