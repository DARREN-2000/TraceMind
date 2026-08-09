"""Root-cause engine and drift tests.

The engine's value depends on two opposite properties, so both are pinned here:
it must *find* a planted cause, and it must stay *silent* when the data is
random. A tool that always produces a confident hypothesis is a random number
generator with a nice font.
"""

from __future__ import annotations

import random
import unittest

from tracemind.analysis import drift, rootcause
from tracemind.core import semconv
from tracemind.core.ids import new_span_id, new_trace_id
from tracemind.core.model import Span, SpanKind, Status, TraceSummary

MODEL = semconv.LLM_MODEL
PROMPT_VERSION = semconv.PROMPT_VERSION
REGION = "deployment.region"


def summary(
    *,
    failed: bool = False,
    duration_ms: float = 1000.0,
    cost_usd: float = 0.01,
    dimensions: dict | None = None,
) -> TraceSummary:
    return TraceSummary(
        trace_id=new_trace_id(),
        root_name="agent.run",
        duration_ms=duration_ms,
        cost_usd=cost_usd,
        span_count=4,
        llm_calls=1,
        input_tokens=800,
        output_tokens=200,
        error_count=1 if failed else 0,
        status=Status.ERROR if failed else Status.OK,
        dimensions=dimensions or {},
    )


class TestPlantedCause(unittest.TestCase):
    """A single dimension value carries almost all failures."""

    def setUp(self) -> None:
        rng = random.Random(7)
        self.traces = []
        for _ in range(400):
            bad_model = rng.random() < 0.3
            model = "gpt-4o-mini" if bad_model else "gpt-4o"
            failed = rng.random() < (0.45 if bad_model else 0.01)
            self.traces.append(
                summary(
                    failed=failed,
                    dimensions={
                        MODEL: model,
                        REGION: rng.choice(["eu-central-1", "us-east-1"]),
                    },
                )
            )
        self.report = rootcause.analyze(self.traces)

    def test_top_hypothesis_is_the_planted_cause(self) -> None:
        top = self.report.hypotheses[0]
        self.assertEqual(top.dimension, MODEL)
        self.assertEqual(top.value, "gpt-4o-mini")

    def test_top_hypothesis_is_statistically_significant(self) -> None:
        self.assertTrue(self.report.hypotheses[0].q_significant)
        self.assertLess(self.report.hypotheses[0].p_value, 0.001)

    def test_lift_and_coverage_are_reported(self) -> None:
        top = self.report.hypotheses[0]
        self.assertGreater(top.lift, 3.0)
        self.assertGreater(top.coverage, 0.8)
        self.assertLessEqual(top.coverage, 1.0)

    def test_irrelevant_dimension_ranks_below_the_real_cause(self) -> None:
        regions = [h for h in self.report.hypotheses if h.dimension == REGION]
        top = self.report.hypotheses[0]
        self.assertTrue(all(h.score < top.score for h in regions))
        self.assertTrue(all(h.coverage < top.coverage for h in regions))

    def test_confidence_interval_brackets_the_rate(self) -> None:
        top = self.report.hypotheses[0]
        self.assertLessEqual(top.ci_low, top.outcome_rate)
        self.assertGreaterEqual(top.ci_high, top.outcome_rate)

    def test_report_serializes(self) -> None:
        payload = self.report.to_dict()
        self.assertIn("hypotheses", payload)
        self.assertIsInstance(payload["hypotheses"][0], dict)

    def test_explain_is_human_readable(self) -> None:
        text = self.report.hypotheses[0].explain()
        self.assertIn("gpt-4o-mini", text)
        self.assertIn("baseline", text)


class TestNoFalseCause(unittest.TestCase):
    """Failures are independent of every dimension: nothing may be flagged."""

    def test_random_failures_produce_no_significant_hypothesis(self) -> None:
        rng = random.Random(11)
        traces = [
            summary(
                failed=rng.random() < 0.15,
                dimensions={
                    MODEL: rng.choice(["gpt-4o", "gpt-4o-mini", "claude-3-5-sonnet"]),
                    PROMPT_VERSION: rng.choice(["5", "6", "7"]),
                    REGION: rng.choice(["eu-central-1", "us-east-1", "ap-south-1"]),
                },
            )
            for _ in range(500)
        ]
        report = rootcause.analyze(traces)
        self.assertFalse([h for h in report.hypotheses if h.q_significant])


class TestConfounding(unittest.TestCase):
    """Model and prompt version ship together; the engine must say so."""

    def test_confounded_dimensions_are_flagged_and_deduplicated(self) -> None:
        rng = random.Random(3)
        traces = []
        for _ in range(400):
            new_release = rng.random() < 0.4
            failed = rng.random() < (0.5 if new_release else 0.02)
            traces.append(
                summary(
                    failed=failed,
                    dimensions={
                        MODEL: "gpt-4o-mini" if new_release else "gpt-4o",
                        PROMPT_VERSION: "7" if new_release else "6",
                    },
                )
            )
        report = rootcause.analyze(traces)
        top = report.hypotheses[0]
        self.assertTrue(
            top.confounded_with,
            "perfectly correlated dimensions must be reported as confounded",
        )
        surviving = [(h.dimension, h.value) for h in report.hypotheses if h.q_significant]
        self.assertEqual(len(surviving), len(set(surviving)))


class TestGuardrails(unittest.TestCase):
    def test_empty_input_is_handled(self) -> None:
        report = rootcause.analyze([])
        self.assertEqual(report.total, 0)
        self.assertTrue(report.warnings)

    def test_no_matching_outcome_is_handled(self) -> None:
        report = rootcause.analyze([summary() for _ in range(50)])
        self.assertEqual(report.affected, 0)
        self.assertEqual(report.hypotheses, [])

    def test_all_traces_failing_warns_about_missing_control_group(self) -> None:
        report = rootcause.analyze([summary(failed=True) for _ in range(50)])
        self.assertTrue(any("control group" in w for w in report.warnings))

    def test_small_sample_is_flagged_not_silently_trusted(self) -> None:
        traces = [summary(failed=index < 2, dimensions={MODEL: "gpt-4o"}) for index in range(12)]
        report = rootcause.analyze(traces)
        self.assertTrue(any("sample" in warning for warning in report.warnings))

    def test_rare_values_below_min_support_are_ignored(self) -> None:
        traces = [summary(failed=True, dimensions={MODEL: "rare-model"})]
        traces += [summary(dimensions={MODEL: "gpt-4o"}) for _ in range(100)]
        report = rootcause.analyze(traces, min_support=5)
        self.assertNotIn("rare-model", [h.value for h in report.hypotheses])


class TestOutcomes(unittest.TestCase):
    def test_slow_outcome_selects_by_duration(self) -> None:
        predicate = rootcause.outcome_slow(2000.0)
        self.assertTrue(predicate(summary(duration_ms=5000)))
        self.assertFalse(predicate(summary(duration_ms=100)))

    def test_expensive_outcome_selects_by_cost(self) -> None:
        predicate = rootcause.outcome_expensive(0.10)
        self.assertTrue(predicate(summary(cost_usd=0.5)))
        self.assertFalse(predicate(summary(cost_usd=0.01)))

    def test_latency_outcome_finds_the_slow_slice(self) -> None:
        rng = random.Random(21)
        traces = []
        for _ in range(300):
            slow_model = rng.random() < 0.25
            traces.append(
                summary(
                    duration_ms=rng.gauss(9000, 800) if slow_model else rng.gauss(900, 120),
                    dimensions={MODEL: "slow-model" if slow_model else "fast-model"},
                )
            )
        report = rootcause.analyze(traces, rootcause.outcome_slow(4000.0), outcome_name="slow")
        self.assertEqual(report.hypotheses[0].value, "slow-model")


class TestSpanBlame(unittest.TestCase):
    def test_blame_points_at_the_failing_child_not_the_root(self) -> None:
        spans_by_trace = {}
        traces = []
        for index in range(40):
            trace_id = new_trace_id()
            root_id = new_span_id()
            failed = index % 2 == 0
            root = Span(
                name="agent.answer_question",
                kind=SpanKind.AGENT,
                trace_id=trace_id,
                span_id=root_id,
                start_time=0.0,
                end_time=2.0,
                status=Status.ERROR if failed else Status.OK,
            )
            child = Span(
                name="tool.parse_json",
                kind=SpanKind.TOOL,
                trace_id=trace_id,
                span_id=new_span_id(),
                parent_span_id=root_id,
                start_time=1.0,
                end_time=1.5,
                status=Status.ERROR if failed else Status.OK,
                attributes={semconv.ERROR_CLASS: "parse"} if failed else {},
            )
            spans_by_trace[trace_id] = [root, child]
            traces.append(summary(failed=failed, dimensions={MODEL: "gpt-4o"}))
            traces[-1].trace_id = trace_id
        report = rootcause.analyze(traces, spans_by_trace=spans_by_trace)
        self.assertTrue(report.span_blame)
        self.assertEqual(report.span_blame[0]["span"], "tool.parse_json")


class TestLatencyBreakdown(unittest.TestCase):
    def test_self_time_identifies_the_guilty_leaf(self) -> None:
        trace_id = new_trace_id()
        root_id = new_span_id()
        slow_id = new_span_id()
        spans = [
            Span(
                name="root",
                kind=SpanKind.AGENT,
                trace_id=trace_id,
                span_id=root_id,
                start_time=0.0,
                end_time=10.0,
            ),
            Span(
                name="wrapper",
                kind=SpanKind.CHAIN,
                trace_id=trace_id,
                span_id=slow_id,
                parent_span_id=root_id,
                start_time=0.0,
                end_time=9.5,
            ),
            Span(
                name="retriever.search",
                kind=SpanKind.RETRIEVER,
                trace_id=trace_id,
                span_id=new_span_id(),
                parent_span_id=slow_id,
                start_time=0.5,
                end_time=9.0,
            ),
        ]
        breakdown = rootcause.latency_breakdown(spans)
        self.assertEqual(breakdown["self_time"][0]["name"], "retriever.search")
        self.assertEqual(
            [item["name"] for item in breakdown["critical_path"]],
            ["root", "wrapper", "retriever.search"],
        )

    def test_empty_trace_does_not_crash(self) -> None:
        self.assertEqual(rootcause.latency_breakdown([])["total_ms"], 0.0)


class TestDrift(unittest.TestCase):
    def _population(self, n: int, *, mean_ms: float, error_rate: float, seed: int):
        rng = random.Random(seed)
        return [
            summary(
                failed=rng.random() < error_rate,
                duration_ms=max(1.0, rng.gauss(mean_ms, mean_ms * 0.15)),
                dimensions={MODEL: "gpt-4o"},
            )
            for _ in range(n)
        ]

    def test_identical_populations_report_no_regression(self) -> None:
        report = drift.compare(
            self._population(200, mean_ms=1000, error_rate=0.05, seed=1),
            self._population(200, mean_ms=1000, error_rate=0.05, seed=2),
        )
        self.assertEqual(report.regressions, [])

    def test_latency_regression_is_detected(self) -> None:
        report = drift.compare(
            self._population(300, mean_ms=1000, error_rate=0.02, seed=3),
            self._population(300, mean_ms=2200, error_rate=0.02, seed=4),
        )
        metrics = {item.metric for item in report.regressions}
        self.assertIn("duration_ms", metrics)

    def test_error_rate_regression_is_detected(self) -> None:
        report = drift.compare(
            self._population(300, mean_ms=1000, error_rate=0.01, seed=5),
            self._population(300, mean_ms=1000, error_rate=0.30, seed=6),
        )
        self.assertIn("error_rate", {item.metric for item in report.regressions})

    def test_tiny_change_is_below_the_effect_floor(self) -> None:
        report = drift.compare(
            self._population(400, mean_ms=1000, error_rate=0.05, seed=7),
            self._population(400, mean_ms=1005, error_rate=0.05, seed=8),
            min_effect=0.05,
        )
        self.assertEqual(report.regressions, [])

    def test_small_samples_are_warned_about(self) -> None:
        report = drift.compare(
            self._population(5, mean_ms=1000, error_rate=0.1, seed=9),
            self._population(5, mean_ms=1000, error_rate=0.1, seed=10),
        )
        self.assertTrue(report.warnings)

    def test_input_drift_separates_traffic_change_from_model_change(self) -> None:
        rng = random.Random(31)
        baseline = self._population(200, mean_ms=1000, error_rate=0.05, seed=11)
        candidate = self._population(200, mean_ms=1000, error_rate=0.05, seed=12)
        for trace in baseline:
            trace.input_tokens = int(rng.gauss(800, 120))
        for trace in candidate:
            trace.input_tokens = int(rng.gauss(6000, 900))  # traffic got much longer
        result = drift.input_drift(baseline, candidate)
        self.assertGreater(result["psi_input_tokens"], 0.25)

    def test_report_serializes(self) -> None:
        report = drift.compare(
            self._population(50, mean_ms=1000, error_rate=0.05, seed=13),
            self._population(50, mean_ms=1000, error_rate=0.05, seed=14),
        )
        self.assertIn("comparisons", report.to_dict())


if __name__ == "__main__":
    unittest.main()
