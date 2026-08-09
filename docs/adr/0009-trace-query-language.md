# ADR 0009: A string query language, ANDed, that refuses bad queries

## Status

Accepted.

## Context

Debugging starts with a question like "which expensive gpt-4o calls failed
after yesterday's deploy?". The alternatives for expressing that were a form
of dropdowns, a JSON filter object, or SQL.

## Decision

A compact string language, parsed into parameterized SQL:

```
error:true model:gpt-4o cost>$0.01 release:2.0.0 last:24h order:cost limit:20
```

Three rules define it.

**1. It is a string.** A string is shareable. An engineer can paste a query
into Slack, a ticket or a runbook, and the recipient gets the exact same view.
A form's state is not shareable, and a JSON filter object is not typeable. The
query is also the unit the API takes (`/api/search?q=`) and the CLI takes
(`tracemind search`), so the dashboard, the API and the terminal all speak one
language rather than three dialects.

**2. Conditions are ANDed. There is no OR.** This is the decision most likely
to be questioned, so: supporting OR means precedence, parentheses, and a real
expression grammar; that is roughly ten times the parser and a much larger
error surface, in exchange for a case that is rare in debugging. Filtering is
almost always narrowing. When a genuine disjunction is needed, two queries
answer it, and `querySql` is available underneath for anything the language
cannot express. The language covers the common path and gets out of the way
for the rest, rather than growing into a worse SQL.

**3. A bad query is an error, never an empty result set.** This is the whole
point of writing a parser instead of a filter chain. `modle:gpt-4o` returns
HTTP 400 with `unknown field 'modle'; did you mean 'model'?` (difflib, cutoff
0.6). `cost>abc` reports that `abc` is not a number for `cost`. `order:banana`
lists the nine things you can order by. A silently empty result is the worst
possible response: it looks exactly like a working query over a healthy system
and quietly teaches the user that the tool is useless.

## Consequences

**Every query is explainable.** `explain()` renders a query back as English -
`traces where error:True and cost>0.001, ordered by cost, limit 3` - which is
shown under the search box. Users learn the syntax by seeing their intent
reflected back, and a misread query becomes visible before it misleads.

**Matched and returned are separate numbers.** `limit:3` reports
`matched 38, returned 3`. Showing 3 rows without the total invites the reader
to conclude there are only three.

**All values are bound parameters.** Table and column identifiers come from a
fixed allowlist; nothing from the user reaches the SQL text. There is a test
that runs `'; DROP TABLE traces; --` as a query and then asserts the traces
table still has all its rows.

**Tokenizing is forgiving where forgiveness is safe.** `text:what's broken`
must not be rejected over an apostrophe, so an unbalanced quote degrades to a
literal instead of raising. Strictness is reserved for things the user got
*wrong*, not things the user typed *naturally*.

**The operator split is position-based.** An earlier version iterated the
operator table in declaration order and split `dim:retrieval.top_k=15` on the
`=`, producing `unknown field 'dim:retrieval.top_k'`. The earliest operator in
the string wins, with a longest-match tie-break.

**Cost.** ~440 lines, no dependencies, and it compiles to a single indexed
query.
