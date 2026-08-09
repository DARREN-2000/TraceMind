"""Session analytics tests.

The important test in this file is the negative one. An earlier version of the
rephrase detector fell back to the root span name when no user input had been
captured, and since every trace in a single-entrypoint service shares that
name, it reported that 54% of users were rephrasing. It was measuring its own
fallback. A signal that cannot be measured must report "unknown", never "yes".
"""

from __future__ import annotations

import unittest

from tracemind.analysis import sessions
from tracemind.core.model import Status, TraceSummary


def turn(
    session: str,
    *,
    index: int = 0,
    failed: bool = False,
    text: str = None,
    cost: float = 0.01,
    started: float = 1_700_000_000.0,
) -> TraceSummary:
    dimensions = {"tracemind.input": text} if text is not None else {}
    return TraceSummary(
        trace_id=f"{session}-{index}",
        root_name="agent.answer_question",
        start_time=started + index * 30.0,
        end_time=started + index * 30.0 + 2.0,
        duration_ms=2000.0,
        span_count=4,
        error_count=1 if failed else 0,
        llm_calls=1,
        input_tokens=800,
        output_tokens=200,
        cost_usd=cost,
        status=Status.ERROR if failed else Status.OK,
        session_id=session,
        user_id="u-1",
        models=["gpt-4o"],
        dimensions=dimensions,
    )


class TestSessionGrouping(unittest.TestCase):
    def test_traces_group_into_sessions(self) -> None:
        traces = [turn("a", index=0), turn("a", index=1), turn("b", index=0)]
        summaries = sessions.summarize_sessions(traces)
        self.assertEqual(len(summaries), 2)
        self.assertEqual({s.session_id: s.turns for s in summaries}, {"a": 2, "b": 1})

    def test_traces_without_a_session_are_reported_not_silently_dropped(self) -> None:
        orphan = turn("x")
        orphan.session_id = None
        report = sessions.session_report([turn("a"), orphan])
        self.assertEqual(report["traces_without_session"], 1)
        self.assertTrue(any("no session id" in w for w in report["warnings"]))

    def test_cost_and_tokens_are_summed_per_session(self) -> None:
        summary = sessions.summarize_sessions(
            [turn("a", index=0, cost=0.01), turn("a", index=1, cost=0.02)]
        )[0]
        self.assertAlmostEqual(summary.cost_usd, 0.03)
        self.assertEqual(summary.total_tokens, 2000)


class TestStruggleSignals(unittest.TestCase):
    def test_a_session_ending_in_error_is_flagged_as_abandoned(self) -> None:
        summary = sessions.summarize_sessions(
            [turn("a", index=0), turn("a", index=1, failed=True)]
        )[0]
        self.assertTrue(summary.ended_in_error)
        self.assertTrue(summary.struggled)

    def test_an_error_recovered_from_is_not_abandonment(self) -> None:
        summary = sessions.summarize_sessions(
            [turn("a", index=0, failed=True), turn("a", index=1)]
        )[0]
        self.assertFalse(summary.ended_in_error)

    def test_a_clean_session_produces_no_signals(self) -> None:
        """If everything is fine, the tool must say nothing."""
        texts = [
            "what is the refund policy for annual plans",
            "schedule a meeting with the design team on tuesday",
            "summarise the quarterly earnings report",
        ]
        summary = sessions.summarize_sessions(
            [turn("a", index=index, text=text) for index, text in enumerate(texts)]
        )[0]
        self.assertEqual(summary.signals, [])
        self.assertFalse(summary.struggled)

    def test_repeated_questions_are_detected_when_input_is_captured(self) -> None:
        traces = [
            turn("a", index=0, text="how do I reset my password"),
            turn("a", index=1, text="how do I reset the password"),
            turn("a", index=2, text="how do I reset my password again"),
        ]
        summary = sessions.summarize_sessions(traces)[0]
        self.assertEqual(summary.repeated_turns, 2)
        self.assertTrue(any("rephrased" in signal for signal in summary.signals))

    def test_unrelated_questions_are_not_rephrases(self) -> None:
        traces = [
            turn("a", index=0, text="what is the refund policy"),
            turn("a", index=1, text="schedule a meeting for tuesday"),
            turn("a", index=2, text="summarise the quarterly earnings report"),
        ]
        self.assertEqual(sessions.summarize_sessions(traces)[0].repeated_turns, 0)


class TestUnmeasurableSignalsReportUnknown(unittest.TestCase):
    """The regression that motivated this module's rewrite."""

    def test_no_captured_input_means_no_rephrase_claim(self) -> None:
        traces = [turn("a", index=index) for index in range(4)]
        summary = sessions.summarize_sessions(traces)[0]
        self.assertEqual(summary.repeated_turns, 0)
        self.assertFalse(summary.inputs_available)
        self.assertFalse(any("rephrased" in signal for signal in summary.signals))

    def test_rephrase_rate_is_none_when_nothing_is_measurable(self) -> None:
        traces = [
            turn(f"s{index}", index=turn_index) for index in range(5) for turn_index in range(2)
        ]
        report = sessions.session_report(traces)
        self.assertIsNone(report["rephrase_rate"])
        self.assertEqual(report["rephrase_measurable_sessions"], 0)
        self.assertTrue(any("could not be measured" in w for w in report["warnings"]))

    def test_rate_is_computed_only_over_measurable_sessions(self) -> None:
        traces = [
            turn("measurable", index=0, text="how do I reset my password"),
            turn("measurable", index=1, text="how do I reset my password again"),
            turn("blind", index=0),
            turn("blind", index=1),
        ]
        report = sessions.session_report(traces)
        self.assertEqual(report["rephrase_measurable_sessions"], 1)
        self.assertEqual(report["rephrase_rate"], 1.0)


class TestReport(unittest.TestCase):
    def test_empty_input_does_not_crash_and_says_so(self) -> None:
        report = sessions.session_report([])
        self.assertEqual(report["sessions"], 0)
        self.assertIn("no sessions", report["summary"])

    def test_small_samples_are_labelled_as_anecdotes(self) -> None:
        report = sessions.session_report([turn("a")])
        self.assertTrue(any("anecdotes" in w for w in report["warnings"]))

    def test_worst_sessions_are_ranked_by_signal_count(self) -> None:
        traces = [turn("clean", index=0)]
        traces += [
            turn("bad", index=0, failed=True),
            turn("bad", index=1, failed=True),
            turn("bad", index=2, failed=True),
        ]
        report = sessions.session_report(traces)
        self.assertEqual(report["worst"][0]["session_id"], "bad")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
