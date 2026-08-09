"""TQL tests.

A query language is judged on three things: it returns the right rows, it says
something useful when the query is wrong, and it cannot be talked into running
someone else's SQL. Empty results for a typo are the failure mode that quietly
teaches users the tool is broken, so mistakes must raise.
"""

from __future__ import annotations

import os
import tempfile
import time
import unittest

from tracemind.core import semconv
from tracemind.core.ids import new_span_id, new_trace_id
from tracemind.core.model import Span, SpanKind, Status
from tracemind.query import tql
from tracemind.store.store import TraceStore


def build_trace(
    *,
    failed: bool = False,
    model: str = "gpt-4o",
    release: str = "1.0.0",
    started: float = 1_700_000_000.0,
    duration_s: float = 1.0,
    cost: float = 0.005,
    session: str = None,
    message: str = "parse failed",
    tool: str = None,
) -> list:
    trace_id = new_trace_id()
    root_id = new_span_id()
    spans = [
        Span(
            name="agent.run",
            kind=SpanKind.AGENT,
            trace_id=trace_id,
            span_id=root_id,
            start_time=started,
            end_time=started + duration_s,
            status=Status.ERROR if failed else Status.OK,
            release=release,
            service="svc",
            environment="prod",
            session_id=session,
        ),
        Span(
            name=f"llm.{model}",
            kind=SpanKind.LLM,
            trace_id=trace_id,
            span_id=new_span_id(),
            parent_span_id=root_id,
            start_time=started + 0.1,
            end_time=started + duration_s - 0.1,
            status=Status.ERROR if failed else Status.OK,
            status_message=message if failed else None,
            attributes={
                semconv.LLM_MODEL: model,
                semconv.LLM_RESPONSE_MODEL: model,
                semconv.LLM_INPUT_TOKENS: 1000,
                semconv.LLM_OUTPUT_TOKENS: 200,
                semconv.COST_USD: cost,
                semconv.COST_SOURCE: "provider",
                semconv.ERROR_CLASS: "parse" if failed else None,
            },
            release=release,
            service="svc",
            environment="prod",
            session_id=session,
        ),
    ]
    if tool:
        spans.append(
            Span(
                name=tool,
                kind=SpanKind.TOOL,
                trace_id=trace_id,
                span_id=new_span_id(),
                parent_span_id=root_id,
                start_time=started + 0.2,
                end_time=started + 0.3,
                status=Status.OK,
                release=release,
                service="svc",
                environment="prod",
            )
        )
    return spans


class TestParsing(unittest.TestCase):
    def test_bare_terms_become_anded_text_searches(self) -> None:
        """Each bare word narrows the result set, matching search-box instinct."""
        parsed = tql.parse("connection reset")
        self.assertEqual(len(parsed.conditions), 2)
        self.assertTrue(all(c.field == "text" for c in parsed.conditions))

    def test_a_quoted_phrase_stays_one_condition(self) -> None:
        parsed = tql.parse('"connection reset by peer"')
        self.assertEqual(len(parsed.conditions), 1)
        self.assertEqual(parsed.conditions[0].value, "connection reset by peer")

    def test_unknown_field_raises_with_a_suggestion(self) -> None:
        """The whole point: a typo must not silently return zero rows."""
        with self.assertRaises(tql.TqlError) as caught:
            tql.parse("modle:gpt-4o")
        message = str(caught.exception)
        self.assertIn("modle", message)
        self.assertIn("model", message)

    def test_bad_number_raises(self) -> None:
        with self.assertRaises(tql.TqlError):
            tql.parse("cost>banana")

    def test_bad_order_lists_the_options(self) -> None:
        with self.assertRaises(tql.TqlError) as caught:
            tql.parse("order:sideways")
        self.assertIn("cost", str(caught.exception))

    def test_duration_units_are_normalised_to_milliseconds(self) -> None:
        self.assertEqual(tql.parse("duration>1.5s").conditions[0].value, 1500.0)
        self.assertEqual(tql.parse("duration>250ms").conditions[0].value, 250.0)

    def test_dollar_and_k_suffixes(self) -> None:
        self.assertEqual(tql.parse("cost>$0.01").conditions[0].value, 0.01)
        self.assertEqual(tql.parse("tokens>12k").conditions[0].value, 12000.0)

    def test_dimension_filter_splits_on_the_first_operator(self) -> None:
        """``dim:a.b=c`` must split on the leading colon, not the inner '='.

        An earlier tokenizer iterated the operator table in declaration order
        and split on the '=' first, producing
        "unknown field 'dim:retrieval.top_k'".
        """
        condition = tql.parse("dim:retrieval.top_k=15").conditions[0]
        self.assertEqual(condition.field, "dim.retrieval.top_k")
        self.assertEqual(condition.value, "15")

    def test_stray_quote_is_tolerated_not_rejected(self) -> None:
        """People type apostrophes. One must not reject the whole query."""
        self.assertTrue(tql.parse("text:what's broken").conditions)
        self.assertTrue(tql.parse('text:"never closed').conditions)

    def test_explain_is_human_readable(self) -> None:
        text = tql.explain("error:true cost>0.01 order:cost limit:5")
        self.assertIn("ordered by cost", text)
        self.assertIn("limit 5", text)


class TestSearchAgainstAStore(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.store = TraceStore(os.path.join(self.directory.name, "q.db"))
        now = time.time()
        for index in range(10):
            self.store.write_spans(
                build_trace(
                    failed=index < 3,
                    model="gpt-4o" if index % 2 == 0 else "gpt-4o-mini",
                    release="2.0.0" if index < 5 else "1.0.0",
                    started=now - 60 * index,
                    duration_s=0.5 + index,
                    cost=0.001 * (index + 1),
                    session=f"s-{index % 3}",
                    message="JSONDecodeError: Expecting value",
                    tool="tool.search_docs" if index < 4 else None,
                )
            )

    def tearDown(self) -> None:
        self.store.close()
        try:
            self.directory.cleanup()
        except PermissionError:
            pass

    def test_error_filter_matches_only_failures(self) -> None:
        result = tql.search(self.store, "error:true")
        self.assertEqual(result["matched"], 3)
        self.assertTrue(all(t["status"] == "error" for t in result["traces"]))

    def test_negation_is_the_complement(self) -> None:
        self.assertEqual(tql.search(self.store, "error:false")["matched"], 7)

    def test_model_filter_reaches_into_spans(self) -> None:
        self.assertEqual(tql.search(self.store, "model:gpt-4o-mini")["matched"], 5)

    def test_tool_filter_matches_tool_spans_only(self) -> None:
        self.assertEqual(tql.search(self.store, "tool:search_docs")["matched"], 4)

    def test_conditions_are_anded(self) -> None:
        both = tql.search(self.store, "error:true release:2.0.0")["matched"]
        self.assertEqual(both, 3)
        self.assertEqual(tql.search(self.store, "error:true release:1.0.0")["matched"], 0)

    def test_numeric_comparison(self) -> None:
        self.assertEqual(tql.search(self.store, "cost>=0.009")["matched"], 2)

    def test_free_text_matches_error_messages(self) -> None:
        self.assertEqual(tql.search(self.store, "JSONDecodeError")["matched"], 3)

    def test_limit_truncates_but_matched_reports_the_total(self) -> None:
        """Showing 2 of 10 must not look like 'there are only 2'."""
        result = tql.search(self.store, "limit:2")
        self.assertEqual(result["returned"], 2)
        self.assertEqual(result["matched"], 10)

    def test_ordering_by_cost_is_descending(self) -> None:
        costs = [t["cost_usd"] for t in tql.search(self.store, "order:cost")["traces"]]
        self.assertEqual(costs, sorted(costs, reverse=True))

    def test_injection_attempt_is_parameterised_not_executed(self) -> None:
        """The classic. If this ever drops the table, everything else is moot."""
        tql.search(self.store, "release:DROP-TABLE-traces")
        tql.search(self.store, 'text:"; DROP TABLE traces; --"')
        self.assertEqual(len(self.store.query_traces(limit=100)), 10)

    def test_session_filter(self) -> None:
        self.assertEqual(tql.search(self.store, "session:s-0")["matched"], 4)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
