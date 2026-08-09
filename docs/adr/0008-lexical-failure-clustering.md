# ADR 0008: Cluster failures lexically, not with embeddings

## Status

Accepted.

## Context

A production LLM system produces thousands of failing spans a day and roughly
a dozen actual problems. The error list is not the problem list: one broken
JSON parser produces 800 rows that differ only in a line number. Engineers
need the dozen, not the thousands.

The obvious modern approach is to embed each error message and cluster the
vectors. It is also the wrong one here.

## Decision

Cluster failures with masked-template normalization plus Jaccard similarity
over character shingles, bucketed by call site.

The pipeline:

1. Take only the **deepest failing span per trace**. A failure propagates up
   the span tree, so counting every failing ancestor triples the count and
   blames the agent loop for a tool's bug.
2. **Normalize** the message: mask UUIDs, URLs, paths, timestamps, hex blobs,
   quoted strings and numbers; reduce a traceback to its exception line.
3. Form a **signature** of `span name | error class | normalized message`.
4. Exact signature match is a dict lookup. Near matches fall back to Jaccard
   over 3-grams at a 0.55 threshold, **only within the same call site bucket**.

## Consequences

**Why not embeddings.** They would require a model dependency, a vector index,
an inference budget and a network call, in a library whose entire premise is
zero runtime dependencies and an embeddable core. They would make clustering
non-deterministic, so a cluster id quoted in a ticket could mean something
different next week. And they would be solving a problem that does not exist:
error messages are machine-generated from a small set of format strings, so
they are *templates with holes*, not natural language. Lexical normalization
recovers the template exactly. Semantic similarity is the right tool for user
prompts and the wrong tool for `JSONDecodeError: Expecting value: line 1`.

**Why the call-site bucket.** This was found by a test, not by design. Two
unrelated failures - `request failed` in `tool.search` and `request failed` in
`llm.gpt-4o` - merged into one cluster. The signature contained both names,
but a long shared message body dominates the shingle overlap and drags the
short name prefix under the threshold. Tuning the threshold cannot fix this;
it trades one wrong merge for another. Restricting fuzzy matching to spans
that failed at the same call site with the same error class makes the
similarity score measure the only thing that legitimately varies: the message.
Where a failure happened is part of what the failure *is*.

**Over-merging is worse than under-merging.** Under-merging shows two rows for
one problem, which is mildly annoying and self-evident. Over-merging hides a
problem completely and reports a confident, wrong count of distinct issues.
The threshold is therefore set conservatively.

**Two occurrences are never a trend.** A cluster seen twice reports `steady`,
not `growing`. Extrapolating a rate from two points is false precision, and an
alerting system that does it will cry wolf.

**Cluster ids are content-addressed** (a SHA-1 prefix of the signature), so the
same problem gets the same id across processes and restarts, and an id pasted
into a ticket still resolves later.

**Cost.** O(n x k) where k is the number of distinct problems per bucket,
which is small by construction. No index to build, no model to load, no state
to persist.

**When this would be wrong.** If failure messages were mostly free-form text
written by an LLM rather than emitted by a runtime, lexical templates would
stop recovering structure and embeddings would win. That is a different
product; if it arrives, the clustering interface is narrow enough to swap.
