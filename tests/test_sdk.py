"""SDK tests: tracer, context propagation, processors, exporters, sampling."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import unittest

import tracemind
from tracemind.core import semconv
from tracemind.core.model import SpanKind, Status
from tracemind.sdk.exporters import JsonlFileExporter, MemoryExporter
from tracemind.sdk.processor import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    TailSamplingPolicy,
    TailSamplingProcessor,
)
from tracemind.sdk.tracer import Tracer, classify_error


def tracer_with_memory() -> tuple[Tracer, MemoryExporter]:
    exporter = MemoryExporter()
    return Tracer(service="test", processor=SimpleSpanProcessor(exporter)), exporter


class TestTracer(unittest.TestCase):
    def test_span_records_and_exports(self) -> None:
        tracer, exporter = tracer_with_memory()
        with tracer.span("work", SpanKind.CHAIN):
            pass
        tracer.flush()
        self.assertEqual(len(exporter.spans), 1)
        self.assertEqual(exporter.spans[0].name, "work")
        self.assertEqual(exporter.spans[0].status, Status.OK)

    def test_nested_spans_share_trace_and_link_parent(self) -> None:
        tracer, exporter = tracer_with_memory()
        with tracer.span("parent") as parent, tracer.span("child") as child:
            self.assertEqual(child.trace_id, parent.trace_id)
            self.assertEqual(child.parent_span_id, parent.span_id)
        tracer.flush()
        self.assertEqual(len(exporter.spans), 2)

    def test_exception_marks_span_failed_and_reraises(self) -> None:
        tracer, exporter = tracer_with_memory()
        with self.assertRaises(ValueError), tracer.span("boom"):
            raise ValueError("nope")
        tracer.flush()
        span = exporter.spans[0]
        self.assertEqual(span.status, Status.ERROR)
        self.assertIn("nope", span.status_message or "")

    def test_context_is_restored_after_exception(self) -> None:
        tracer, _ = tracer_with_memory()
        with tracer.span("outer"):
            try:
                with tracer.span("inner"):
                    raise RuntimeError("x")
            except RuntimeError:
                pass
            with tracer.span("sibling") as sibling:
                self.assertEqual(sibling.name, "sibling")
        # No leaked current span after the root closes.
        self.assertIsNone(tracemind.current_span())

    def test_observe_decorator_sync(self) -> None:
        tracer, exporter = tracer_with_memory()
        tracemind.set_tracer(tracer)

        @tracemind.observe(kind=SpanKind.TOOL)
        def add(a: int, b: int) -> int:
            return a + b

        self.assertEqual(add(2, 3), 5)
        tracer.flush()
        self.assertEqual(exporter.spans[0].kind, SpanKind.TOOL)

    def test_observe_decorator_async(self) -> None:
        tracer, exporter = tracer_with_memory()
        tracemind.set_tracer(tracer)

        @tracemind.observe()
        async def work() -> str:
            await asyncio.sleep(0)
            return "done"

        self.assertEqual(asyncio.run(work()), "done")
        tracer.flush()
        self.assertEqual(len(exporter.spans), 1)

    def test_threads_get_independent_traces(self) -> None:
        tracer, exporter = tracer_with_memory()
        tracemind.set_tracer(tracer)

        def work(index: int) -> None:
            with tracer.span(f"thread-{index}"), tracer.span("child"):
                pass

        threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        tracer.flush()
        trace_ids = {span.trace_id for span in exporter.spans}
        self.assertEqual(len(trace_ids), 8)
        self.assertEqual(len(exporter.spans), 16)

    def test_record_llm_prices_the_span(self) -> None:
        tracer, exporter = tracer_with_memory()
        tracemind.set_tracer(tracer)
        with tracer.span("root"):
            tracemind.record_llm(
                model="gpt-4o", input_tokens=1000, output_tokens=500, completion="hi"
            )
        tracer.flush()
        llm = [span for span in exporter.spans if span.kind == SpanKind.LLM][0]
        self.assertGreater(float(llm.get(semconv.COST_USD) or 0), 0)

    def test_disabled_tracer_is_a_noop(self) -> None:
        exporter = MemoryExporter()
        tracer = Tracer(service="t", processor=SimpleSpanProcessor(exporter), enabled=False)
        with tracer.span("ignored"):
            pass
        tracer.flush()
        self.assertEqual(exporter.spans, [])


class TestErrorClassification(unittest.TestCase):
    def test_classifies_common_provider_errors(self) -> None:
        cases = {
            "rate limit exceeded, please retry": "rate_limit",
            "Request timed out after 60s": "timeout",
            "maximum context length is 8192 tokens": "context_length",
            "content filter triggered": "content_filter",
            "invalid api key provided": "auth",
        }
        for message, expected in cases.items():
            self.assertEqual(classify_error(RuntimeError(message)), expected, message)

    def test_unknown_error_is_labelled_unknown(self) -> None:
        self.assertEqual(classify_error(RuntimeError("something odd")), "unknown")


class TestProcessors(unittest.TestCase):
    def test_batch_processor_flushes_everything(self) -> None:
        exporter = MemoryExporter()
        processor = BatchSpanProcessor(exporter, max_batch_size=4, schedule_delay_ms=60_000)
        tracer = Tracer(service="t", processor=processor)
        for index in range(23):
            with tracer.span(f"s{index}"):
                pass
        tracer.shutdown()
        self.assertEqual(len(exporter.spans), 23)

    def test_tail_sampling_keeps_all_errors(self) -> None:
        exporter = MemoryExporter()
        policy = TailSamplingPolicy(base_rate=0.0, keep_errors=True)
        processor = TailSamplingProcessor(SimpleSpanProcessor(exporter), policy)
        tracer = Tracer(service="t", processor=processor)
        for index in range(20):
            with tracer.span(f"ok-{index}"):
                pass
        for index in range(5):
            try:
                with tracer.span(f"bad-{index}"):
                    raise RuntimeError("x")
            except RuntimeError:
                pass
        tracer.shutdown()
        kept = {span.trace_id for span in exporter.spans}
        self.assertEqual(len(kept), 5)

    def test_tail_sampling_keeps_slow_traces(self) -> None:
        exporter = MemoryExporter()
        policy = TailSamplingPolicy(base_rate=0.0, keep_errors=False, slow_ms=1.0)
        processor = TailSamplingProcessor(SimpleSpanProcessor(exporter), policy)
        tracer = Tracer(service="t", processor=processor)
        import time as _time

        with tracer.span("slow"):
            _time.sleep(0.01)
        tracer.shutdown()
        self.assertTrue(exporter.spans)


class TestExporters(unittest.TestCase):
    def test_jsonl_exporter_writes_parsable_lines(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "spans.jsonl")
            tracer = Tracer(service="t", processor=SimpleSpanProcessor(JsonlFileExporter(path)))
            with tracer.span("one"):
                pass
            tracer.shutdown()
            with open(path, encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["name"], "one")

    def test_exporter_failure_does_not_break_the_application(self) -> None:
        class Broken(MemoryExporter):
            def export(self, spans):  # type: ignore[override]
                raise OSError("disk on fire")

        tracer = Tracer(service="t", processor=SimpleSpanProcessor(Broken()))
        with tracer.span("still works"):
            pass
        tracer.flush()  # must not raise


if __name__ == "__main__":
    unittest.main()
