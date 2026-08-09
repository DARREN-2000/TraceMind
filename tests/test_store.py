"""Storage tests: idempotency, rollups, dimensions, queries, concurrency."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest

from tracemind.core import semconv
from tracemind.core.ids import new_span_id, new_trace_id
from tracemind.core.model import Span, SpanKind, Status
from tracemind.store.store import TraceStore, summarize


def build_trace(
    *,
    failed: bool = False,
    model: str = "gpt-4o",
    release: str = "1.0.0",
    started: float = 1_700_000_000.0,
    duration_s: float = 1.0,
) -> list[Span]:
    trace_id = new_trace_id()
    root_id = new_span_id()
    root = Span(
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
    )
    llm = Span(
        name=f"llm.{model}",
        kind=SpanKind.LLM,
        trace_id=trace_id,
        span_id=new_span_id(),
        parent_span_id=root_id,
        start_time=started + 0.1,
        end_time=started + duration_s - 0.1,
        status=Status.ERROR if failed else Status.OK,
        status_message="parse failed" if failed else None,
        attributes={
            semconv.LLM_MODEL: model,
            semconv.LLM_RESPONSE_MODEL: model,
            semconv.LLM_INPUT_TOKENS: 1000,
            semconv.LLM_OUTPUT_TOKENS: 200,
            semconv.COST_USD: 0.005,
            semconv.COST_SOURCE: "provider",
            semconv.ERROR_CLASS: "parse" if failed else None,
        },
        release=release,
        service="svc",
        environment="prod",
    )
    return [root, llm]


class StoreTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.store = TraceStore(os.path.join(self.directory.name, "t.db"))

    def tearDown(self) -> None:
        self.store.close()
        self.directory.cleanup()


class TestWrites(StoreTestCase):
    def test_write_and_read_back(self) -> None:
        spans = build_trace()
        self.assertEqual(self.store.write_spans(spans), 2)
        loaded = self.store.get_trace_spans(spans[0].trace_id)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0].name, "agent.run")

    def test_writes_are_idempotent(self) -> None:
        spans = build_trace()
        self.store.write_spans(spans)
        self.store.write_spans(spans)
        self.assertEqual(len(self.store.get_trace_spans(spans[0].trace_id)), 2)
        self.assertEqual(len(self.store.query_traces()), 1)

    def test_empty_write_is_a_noop(self) -> None:
        self.assertEqual(self.store.write_spans([]), 0)

    def test_rollup_totals(self) -> None:
        spans = build_trace()
        self.store.write_spans(spans)
        trace = self.store.query_traces()[0]
        self.assertEqual(trace.input_tokens, 1000)
        self.assertEqual(trace.output_tokens, 200)
        self.assertAlmostEqual(trace.cost_usd, 0.005)
        self.assertEqual(trace.llm_calls, 1)
        self.assertEqual(trace.status, Status.OK)

    def test_error_status_propagates_to_rollup(self) -> None:
        self.store.write_spans(build_trace(failed=True))
        trace = self.store.query_traces()[0]
        self.assertEqual(trace.status, Status.ERROR)
        self.assertEqual(trace.error_count, 2)

    def test_concurrent_writers_do_not_corrupt(self) -> None:
        def writer() -> None:
            try:
                for _ in range(20):
                    self.store.write_spans(build_trace())
            finally:
                self.store.close()

        threads = [threading.Thread(target=writer) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(self.store.query_traces(limit=1000)), 80)


class TestQueries(StoreTestCase):
    def setUp(self) -> None:
        super().setUp()
        base = time.time() - 3600
        for index in range(10):
            self.store.write_spans(
                build_trace(
                    failed=index % 5 == 0,
                    release="1.0.0" if index < 5 else "2.0.0",
                    started=base + index,
                    duration_s=1.0 + index,
                )
            )

    def test_filter_by_status(self) -> None:
        self.assertEqual(len(self.store.query_traces(status="error")), 2)

    def test_filter_by_release(self) -> None:
        self.assertEqual(len(self.store.query_traces(release="2.0.0")), 5)

    def test_filter_by_duration(self) -> None:
        results = self.store.query_traces(min_duration_ms=5000)
        self.assertTrue(all(trace.duration_ms >= 5000 for trace in results))

    def test_limit_and_offset(self) -> None:
        first = self.store.query_traces(limit=3)
        second = self.store.query_traces(limit=3, offset=3)
        self.assertEqual(len(first), 3)
        self.assertTrue(set(t.trace_id for t in first).isdisjoint(t.trace_id for t in second))

    def test_stats_are_consistent(self) -> None:
        stats = self.store.stats()
        self.assertEqual(stats["traces"], 10)
        self.assertAlmostEqual(stats["error_rate"], 0.2)
        self.assertGreater(stats["p95_duration_ms"], 0)

    def test_timeseries_buckets(self) -> None:
        series = self.store.timeseries(bucket_s=3600)
        self.assertTrue(series)
        self.assertEqual(sum(item["traces"] for item in series), 10)

    def test_missing_trace_returns_none(self) -> None:
        self.assertIsNone(self.store.get_trace("does-not-exist"))


class TestSummarize(unittest.TestCase):
    def test_dimensions_include_model_and_release(self) -> None:
        summary = summarize(build_trace(model="gpt-4o", release="9.9.9"))
        self.assertEqual(summary.dimensions[semconv.LLM_MODEL], "gpt-4o")
        self.assertEqual(summary.dimensions[semconv.SERVICE_VERSION], "9.9.9")

    def test_mixed_values_are_marked(self) -> None:
        spans = build_trace(model="gpt-4o")
        other = build_trace(model="claude-3-5-sonnet")[1]
        other.trace_id = spans[0].trace_id
        other.parent_span_id = spans[0].span_id
        summary = summarize([*spans, other])
        self.assertEqual(summary.dimensions[semconv.LLM_MODEL], "<mixed>")
        self.assertEqual(len(summary.models), 2)

    def test_failure_dimensions_point_at_the_failing_span(self) -> None:
        summary = summarize(build_trace(failed=True))
        self.assertIn("tracemind.failure.span", summary.dimensions)
        self.assertEqual(summary.dimensions[semconv.ERROR_CLASS], "parse")


class TestRetention(StoreTestCase):
    def test_prune_removes_old_traces_only(self) -> None:
        old = build_trace(started=time.time() - 90 * 86400)
        recent = build_trace(started=time.time() - 60)
        self.store.write_spans(old)
        self.store.write_spans(recent)
        self.assertEqual(self.store.prune(older_than_days=30), 1)
        remaining = self.store.query_traces()
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0].trace_id, recent[0].trace_id)


if __name__ == "__main__":
    unittest.main()
