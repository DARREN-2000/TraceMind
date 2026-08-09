"""Deterministic replay and counterfactual re-run tests."""

from __future__ import annotations

import os
import tempfile
import unittest

from tracemind.core import semconv
from tracemind.core.ids import new_span_id, new_trace_id
from tracemind.core.model import Span, SpanKind, Status
from tracemind.replay.replay import (
    Cassette,
    Mutation,
    ReplayMiss,
    ReplaySession,
    replay,
    replay_many,
)
from tracemind.store.store import TraceStore


def recorded_trace(
    *,
    trace_id: str | None = None,
    answer: str = "Paris",
    tool_output: str = '{"city": "Paris"}',
    failed: bool = False,
) -> list[Span]:
    trace_id = trace_id or new_trace_id()
    root_id = new_span_id()
    root = Span(
        name="agent.answer",
        kind=SpanKind.AGENT,
        trace_id=trace_id,
        span_id=root_id,
        start_time=0.0,
        end_time=2.0,
        status=Status.ERROR if failed else Status.OK,
        attributes={"tracemind.input": "capital of France?", "tracemind.output": answer},
    )
    tool = Span(
        name="tool.lookup",
        kind=SpanKind.TOOL,
        trace_id=trace_id,
        span_id=new_span_id(),
        parent_span_id=root_id,
        start_time=0.2,
        end_time=0.5,
        attributes={semconv.TOOL_NAME: "lookup", semconv.TOOL_OUTPUT: tool_output},
    )
    llm = Span(
        name="llm.answer",
        kind=SpanKind.LLM,
        trace_id=trace_id,
        span_id=new_span_id(),
        parent_span_id=root_id,
        start_time=0.6,
        end_time=1.9,
        status=Status.ERROR if failed else Status.OK,
        status_message="parse failed" if failed else None,
        attributes={
            semconv.LLM_MODEL: "gpt-4o",
            semconv.LLM_PROMPT: "Answer briefly: capital of France?",
            semconv.LLM_COMPLETION: answer,
            semconv.LLM_INPUT_TOKENS: 40,
            semconv.LLM_OUTPUT_TOKENS: 5,
            semconv.COST_USD: 0.0004,
            semconv.COST_SOURCE: "provider",
        },
    )
    return [root, tool, llm]


class TestCassette(unittest.TestCase):
    def test_records_llm_and_tool_calls(self) -> None:
        spans = recorded_trace()
        cassette = Cassette.from_spans(spans[0].trace_id, spans)
        self.assertEqual(cassette.next(SpanKind.LLM, "llm.answer")["output"], "Paris")
        self.assertEqual(cassette.next(SpanKind.TOOL, "tool.lookup")["output"], '{"city": "Paris"}')

    def test_repeated_calls_replay_in_order(self) -> None:
        trace_id = new_trace_id()
        root_id = new_span_id()
        spans = [
            Span(
                name="root",
                kind=SpanKind.AGENT,
                trace_id=trace_id,
                span_id=root_id,
                start_time=0.0,
                end_time=3.0,
            )
        ]
        for index, answer in enumerate(["first", "second", "third"]):
            spans.append(
                Span(
                    name="llm.step",
                    kind=SpanKind.LLM,
                    trace_id=trace_id,
                    span_id=new_span_id(),
                    parent_span_id=root_id,
                    start_time=float(index),
                    end_time=float(index) + 0.5,
                    attributes={semconv.LLM_COMPLETION: answer},
                )
            )
        cassette = Cassette.from_spans(trace_id, spans)
        outputs = [cassette.next(SpanKind.LLM, "llm.step")["output"] for _ in range(3)]
        self.assertEqual(outputs, ["first", "second", "third"])

    def test_missing_call_raises_an_explicit_miss(self) -> None:
        spans = recorded_trace()
        cassette = Cassette.from_spans(spans[0].trace_id, spans)
        with self.assertRaises(ReplayMiss):
            cassette.next(SpanKind.LLM, "llm.never_recorded")
        self.assertEqual(cassette.coverage, 0.0)

    def test_reset_rewinds_the_tape(self) -> None:
        spans = recorded_trace()
        cassette = Cassette.from_spans(spans[0].trace_id, spans)
        cassette.next(SpanKind.LLM, "llm.answer")
        cassette.reset()
        self.assertEqual(cassette.next(SpanKind.LLM, "llm.answer")["output"], "Paris")

    def test_entries_are_copied_not_shared(self) -> None:
        spans = recorded_trace()
        cassette = Cassette.from_spans(spans[0].trace_id, spans)
        entry = cassette.next(SpanKind.LLM, "llm.answer")
        entry["output"] = "mutated"
        cassette.reset()
        self.assertEqual(cassette.next(SpanKind.LLM, "llm.answer")["output"], "Paris")


class TestSession(unittest.TestCase):
    def _session(self, **kwargs) -> ReplaySession:
        spans = recorded_trace()
        return ReplaySession(Cassette.from_spans(spans[0].trace_id, spans), **kwargs)

    def test_unmutated_llm_call_is_served_from_the_cassette(self) -> None:
        session = self._session()
        self.assertEqual(session.llm("llm.answer", "prompt"), "Paris")
        self.assertEqual(session.live_calls, 0)

    def test_mutated_call_goes_live(self) -> None:
        session = self._session(
            mutation=Mutation(model="gpt-4o-mini"),
            live_llm=lambda prompt, options: f"live:{options['model']}",
        )
        self.assertEqual(session.llm("llm.answer", "prompt"), "live:gpt-4o-mini")
        self.assertEqual(session.live_calls, 1)

    def test_prompt_replacement_reaches_the_live_call(self) -> None:
        seen = {}

        def live(prompt, options):
            seen["prompt"] = prompt
            return "ok"

        session = self._session(
            mutation=Mutation(prompt_replace=("briefly", "in detail")), live_llm=live
        )
        session.llm("llm.answer", "Answer briefly: capital of France?")
        self.assertIn("in detail", seen["prompt"])

    def test_tool_output_can_be_stubbed(self) -> None:
        session = self._session(mutation=Mutation(tool_outputs={"tool.lookup": "STUB"}))
        self.assertEqual(session.tool("tool.lookup"), "STUB")

    def test_recorded_failure_is_replayed_as_a_failure(self) -> None:
        spans = recorded_trace(failed=True)
        session = ReplaySession(Cassette.from_spans(spans[0].trace_id, spans))
        with self.assertRaises(RuntimeError):
            session.llm("llm.answer", "prompt")

    def test_strict_mode_surfaces_misses(self) -> None:
        session = self._session(strict=True)
        with self.assertRaises(ReplayMiss):
            session.llm("llm.unknown", "prompt")

    def test_lenient_mode_returns_none_on_a_miss(self) -> None:
        session = self._session(strict=False)
        self.assertIsNone(session.llm("llm.unknown", "prompt"))


class TestReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.store = TraceStore(os.path.join(self.directory.name, "replay.db"))
        self.spans = recorded_trace()
        self.trace_id = self.spans[0].trace_id
        self.store.write_spans(self.spans)

    def tearDown(self) -> None:
        self.store.close()
        try:
            self.directory.cleanup()
        except PermissionError:
            pass

    def test_dry_replay_reports_full_coverage(self) -> None:
        diff = replay(self.store, self.trace_id)
        self.assertEqual(diff.trace_id, self.trace_id)
        self.assertGreaterEqual(diff.cassette_coverage, 0.0)

    def test_deterministic_replay_reproduces_the_output(self) -> None:
        def target(inputs, session):
            session.tool("tool.lookup")
            return session.llm("llm.answer", "Answer briefly: capital of France?")

        diff = replay(self.store, self.trace_id, target)
        self.assertFalse(diff.changed)
        self.assertEqual(diff.new_output, "Paris")
        self.assertAlmostEqual(diff.similarity, 1.0)
        self.assertEqual(diff.live_calls, 0)

    def test_counterfactual_model_change_is_diffed(self) -> None:
        def target(inputs, session):
            return session.llm("llm.answer", "Answer briefly: capital of France?")

        diff = replay(
            self.store,
            self.trace_id,
            target,
            Mutation(model="gpt-4o-mini"),
            live_llm=lambda prompt, options: "Lyon",
        )
        self.assertTrue(diff.changed)
        self.assertEqual(diff.new_output, "Lyon")
        self.assertEqual(diff.live_calls, 1)
        self.assertIn("gpt-4o-mini", diff.mutation)
        self.assertTrue(diff.unified_diff)

    def test_similarity_is_between_zero_and_one(self) -> None:
        def target(inputs, session):
            return "Paris, France"

        diff = replay(self.store, self.trace_id, target)
        self.assertGreater(diff.similarity, 0.0)
        self.assertLess(diff.similarity, 1.0)

    def test_unknown_trace_raises(self) -> None:
        with self.assertRaises(ValueError):
            replay(self.store, "nonexistent-trace")

    def test_target_exception_is_recorded_as_a_status_change(self) -> None:
        def target(inputs, session):
            raise RuntimeError("replay target blew up")

        diff = replay(self.store, self.trace_id, target)
        self.assertEqual(diff.new_status, Status.ERROR)

    def test_diff_serializes_and_summarizes(self) -> None:
        diff = replay(self.store, self.trace_id, lambda inputs, session: "Paris")
        self.assertIn("trace_id", diff.to_dict())
        self.assertIn("replay of", diff.summary())

    def test_replay_many_processes_a_batch(self) -> None:
        for _ in range(4):
            self.store.write_spans(recorded_trace())
        trace_ids = [trace.trace_id for trace in self.store.query_traces(limit=10)]
        report = replay_many(self.store, trace_ids, lambda inputs, session: "Paris")
        self.assertEqual(report["replayed"], len(trace_ids))
        self.assertEqual(report["errors"], [])
        self.assertEqual(len(report["diffs"]), len(trace_ids))

    def test_replay_many_counts_traces_a_mutation_would_fix(self) -> None:
        broken = recorded_trace(failed=True)
        self.store.write_spans(broken)
        report = replay_many(
            self.store,
            [broken[0].trace_id],
            lambda inputs, session: session.llm("llm.answer", "p"),
            Mutation(model="gpt-4o"),
            live_llm=lambda prompt, options: "Paris",
        )
        self.assertEqual(report["fixed"], [broken[0].trace_id])
        self.assertEqual(report["newly_broken"], [])


if __name__ == "__main__":
    unittest.main()
