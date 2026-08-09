"""Clustering tests.

A clusterer has two ways to be useless, and both must be tested:

1. It fails to merge the same failure when the variable parts differ, leaving
   you with the error list you already had.
2. It merges genuinely different failures, which is worse - it hides problems
   and reports a confident wrong number of distinct issues.

So every test here is paired: something must collapse, and something must stay
apart.
"""

from __future__ import annotations

import time
import unittest

from tracemind.analysis import clustering
from tracemind.core import semconv
from tracemind.core.ids import new_span_id, new_trace_id
from tracemind.core.model import Span, SpanKind, Status


def failing_span(
    message: str,
    *,
    name: str = "tool.parse_json",
    error_class: str = "parse",
    started: float = 1_700_000_000.0,
    trace_id: str = None,
    span_id: str = None,
    parent_span_id: str = None,
) -> Span:
    return Span(
        name=name,
        kind=SpanKind.TOOL,
        trace_id=trace_id or new_trace_id(),
        span_id=span_id or new_span_id(),
        parent_span_id=parent_span_id,
        start_time=started,
        end_time=started + 0.1,
        status=Status.ERROR,
        status_message=message,
        attributes={semconv.ERROR_CLASS: error_class},
    )


class TestNormalisation(unittest.TestCase):
    def test_variable_parts_are_masked(self) -> None:
        first = clustering.normalize_message(
            "timeout after 30s calling https://api.example.com/v1/chat"
        )
        second = clustering.normalize_message(
            "timeout after 45s calling https://api.example.com/v2/chat"
        )
        self.assertEqual(first, second)

    def test_uuids_and_hex_are_masked(self) -> None:
        first = clustering.normalize_message(
            "record 1b4e28ba-2fa1-11d2-883f-0016d3cca427 not found"
        )
        second = clustering.normalize_message(
            "record 3f2504e0-4f89-11d3-9a0c-0305e82c3301 not found"
        )
        self.assertEqual(first, second)
        self.assertIn("<uuid>", first)

    def test_different_errors_do_not_normalise_together(self) -> None:
        self.assertNotEqual(
            clustering.normalize_message("connection reset by peer"),
            clustering.normalize_message("context length exceeded"),
        )

    def test_traceback_reduces_to_the_exception_line(self) -> None:
        text = (
            "Traceback (most recent call last):\n"
            '  File "/app/main.py", line 42, in run\n'
            "    parse(payload)\n"
            "ValueError: bad payload"
        )
        self.assertIn("valueerror", clustering.normalize_message(text))
        self.assertNotIn("traceback", clustering.normalize_message(text))


class TestClustering(unittest.TestCase):
    def test_same_failure_with_varying_numbers_collapses_to_one(self) -> None:
        spans = [
            failing_span(f"timeout after {seconds}s waiting for tool")
            for seconds in (30, 31, 45, 60, 12)
        ]
        report = clustering.cluster_failures(spans)
        self.assertEqual(report["distinct_problems"], 1)
        self.assertEqual(report["clusters"][0]["count"], 5)

    def test_genuinely_different_failures_stay_apart(self) -> None:
        """The failure mode that matters: over-merging hides real problems."""
        spans = [
            failing_span("connection reset by peer"),
            failing_span("connection reset by peer"),
            failing_span("context length exceeded for model"),
            failing_span("context length exceeded for model"),
            failing_span("invalid api key provided"),
        ]
        report = clustering.cluster_failures(spans)
        self.assertEqual(report["distinct_problems"], 3)

    def test_same_message_from_different_call_sites_stays_apart(self) -> None:
        """Where it broke is part of the identity of the problem."""
        spans = [
            failing_span("request failed", name="tool.search"),
            failing_span("request failed", name="tool.search"),
            failing_span("request failed", name="llm.gpt-4o"),
            failing_span("request failed", name="llm.gpt-4o"),
        ]
        report = clustering.cluster_failures(spans)
        self.assertEqual(report["distinct_problems"], 2)

    def test_only_the_deepest_failing_span_per_trace_is_counted(self) -> None:
        """A failure propagates up the tree; counting the chain triples it."""
        trace_id = new_trace_id()
        root_id = new_span_id()
        child_id = new_span_id()
        spans = [
            failing_span(
                "agent failed",
                name="agent.run",
                trace_id=trace_id,
                span_id=root_id,
            ),
            failing_span(
                "chain failed",
                name="chain.step",
                trace_id=trace_id,
                span_id=child_id,
                parent_span_id=root_id,
            ),
            failing_span(
                "JSONDecodeError: Expecting value",
                trace_id=trace_id,
                span_id=new_span_id(),
                parent_span_id=child_id,
            ),
        ]
        report = clustering.cluster_failures(spans)
        self.assertEqual(report["failures"], 1)
        self.assertEqual(report["distinct_problems"], 1)
        self.assertIn("JSONDecodeError", report["clusters"][0]["example_message"])

    def test_successful_spans_are_ignored(self) -> None:
        ok = Span(name="tool.ok", kind=SpanKind.TOOL, status=Status.OK)
        report = clustering.cluster_failures([ok])
        self.assertEqual(report["failures"], 0)
        self.assertEqual(report["clusters"], [])

    def test_labels_distinguish_two_failures_of_the_same_tool(self) -> None:
        spans = [
            failing_span("JSONDecodeError: Expecting value"),
            failing_span("JSONDecodeError: Expecting value"),
            failing_span("context length exceeded for model"),
            failing_span("context length exceeded for model"),
        ]
        labels = {c["label"] for c in clustering.cluster_failures(spans)["clusters"]}
        self.assertEqual(len(labels), 2)

    def test_cluster_ids_are_stable_across_runs(self) -> None:
        """A cluster id is quoted in tickets; it must mean the same thing later."""
        spans = [failing_span("timeout after 30s waiting for tool")]
        first = clustering.cluster_failures(spans)["clusters"][0]["cluster_id"]
        second = clustering.cluster_failures(spans)["clusters"][0]["cluster_id"]
        self.assertEqual(first, second)


class TestTrends(unittest.TestCase):
    def test_a_recent_first_sighting_is_new(self) -> None:
        now = time.time()
        spans = [
            failing_span("brand new failure mode", started=now - offset)
            for offset in (300, 200, 100)
        ]
        report = clustering.cluster_failures(spans, now=now)
        self.assertTrue(report["clusters"][0]["is_new"])
        self.assertEqual(report["new_problems"], 1)

    def test_an_old_steady_failure_is_not_new(self) -> None:
        now = time.time()
        day = 86400.0
        spans = [
            failing_span("long standing failure", started=now - day * factor)
            for factor in (4, 3, 2, 1)
        ]
        report = clustering.cluster_failures(spans, now=now)
        self.assertFalse(report["clusters"][0]["is_new"])

    def test_two_occurrences_are_never_labelled_a_trend(self) -> None:
        """Two points is not a trend, and saying so would be false precision."""
        now = time.time()
        day = 86400.0
        spans = [
            failing_span("occasional failure", started=now - day * 3),
            failing_span("occasional failure", started=now - 60),
        ]
        report = clustering.cluster_failures(spans, now=now)
        self.assertEqual(report["clusters"][0]["trend"], "steady")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
