"""Regression tests for the root-cause engine's dimension exclusions.

These exclusions are the difference between a root-cause engine and a
correlation toy, and they had no test. Two classes of dimension must never be
reported as a cause, no matter how strong the correlation:

1. Outcome-derived dimensions. "tracemind.failure.span" is populated *because*
   the trace failed. Reporting it as a cause of failure is circular, and it
   would always rank first because the correlation is perfect.

2. Truncation-biased dimensions. A trace that dies in its second span has a
   small span_count because it failed, not the other way around. The arrow of
   causality points backwards, so "short traces fail more" is guaranteed and
   useless.

The engine must still find genuine causes in the same data; an engine that
excludes everything passes half of this file and is worthless.
"""

from __future__ import annotations

import unittest

from tracemind.analysis import rootcause
from tracemind.core.model import Status, TraceSummary


def trace(index: int, *, failed: bool, **dimensions) -> TraceSummary:
    return TraceSummary(
        trace_id=f"t-{index}",
        root_name="agent.run",
        start_time=1_700_000_000.0 + index,
        end_time=1_700_000_002.0 + index,
        duration_ms=2000.0,
        span_count=4,
        error_count=1 if failed else 0,
        llm_calls=1,
        cost_usd=0.01,
        status=Status.ERROR if failed else Status.OK,
        dimensions=dict(dimensions),
    )


def population(dimension: str) -> list:
    """120 traces where `dimension` is a perfect predictor of failure.

    A real cause (model=gpt-4o-mini) is planted alongside it, correlated but
    not perfectly, so the engine has something legitimate to find.
    """
    traces = []
    for index in range(120):
        failed = index < 40
        dimensions = {
            dimension: "tool.parse_json" if failed else "none",
            "gen_ai.request.model": "gpt-4o-mini" if index < 55 else "gpt-4o",
        }
        traces.append(trace(index, failed=failed, **dimensions))
    return traces


class TestOutcomeDerivedDimensionsAreExcluded(unittest.TestCase):
    def test_the_constants_are_what_the_engine_actually_checks(self) -> None:
        self.assertIn("tracemind.failure.", rootcause.OUTCOME_DERIVED_PREFIXES)
        self.assertIn("tracemind.error.", rootcause.OUTCOME_DERIVED_PREFIXES)

    def test_a_perfect_circular_predictor_is_never_reported(self) -> None:
        report = rootcause.analyze(population("tracemind.failure.span"))
        dimensions = {h.dimension for h in report.hypotheses}
        self.assertNotIn("tracemind.failure.span", dimensions)

    def test_every_outcome_derived_prefix_is_excluded(self) -> None:
        for prefix in rootcause.OUTCOME_DERIVED_PREFIXES:
            with self.subTest(prefix=prefix):
                key = prefix + "kind"
                report = rootcause.analyze(population(key))
                self.assertNotIn(key, {h.dimension for h in report.hypotheses})

    def test_a_real_cause_is_still_found_in_the_same_data(self) -> None:
        """Excluding everything would also pass the tests above."""
        report = rootcause.analyze(population("tracemind.failure.span"))
        self.assertIn("gen_ai.request.model", {h.dimension for h in report.hypotheses})


class TestTruncationBiasedDimensionsAreExcluded(unittest.TestCase):
    def test_the_shape_dimensions_are_listed(self) -> None:
        self.assertIn("tracemind.shape.span_count", rootcause.TRUNCATION_BIASED_DIMENSIONS)
        self.assertIn("tracemind.shape.llm_calls", rootcause.TRUNCATION_BIASED_DIMENSIONS)

    def test_none_of_them_can_be_reported_as_a_cause(self) -> None:
        for dimension in sorted(rootcause.TRUNCATION_BIASED_DIMENSIONS):
            with self.subTest(dimension=dimension):
                report = rootcause.analyze(population(dimension))
                self.assertNotIn(dimension, {h.dimension for h in report.hypotheses})

    def test_a_similarly_named_but_legitimate_dimension_survives(self) -> None:
        """The filter must be exact, not a prefix match on 'tracemind.shape.'.

        Retry counts and input sizes are set before the outcome is known, so
        they are fair game; blanket-excluding the namespace would throw away
        real signal.
        """
        traces = []
        for index in range(120):
            failed = index < 40
            traces.append(
                trace(
                    index,
                    failed=failed,
                    **{"tracemind.shape.input_tokens": "large" if failed else "small"},
                )
            )
        report = rootcause.analyze(traces)
        self.assertIn("tracemind.shape.input_tokens", {h.dimension for h in report.hypotheses})


class TestExclusionsDoNotDistortTheRest(unittest.TestCase):
    def test_excluded_dimensions_do_not_consume_the_multiple_testing_budget(self) -> None:
        """Excluded dimensions must be dropped before FDR correction.

        If they were merely filtered from the output, they would still inflate
        the number of tests and drag genuine findings below significance.
        """
        clean = []
        noisy = []
        for index in range(120):
            failed = index < 40
            model = "gpt-4o-mini" if index < 55 else "gpt-4o"
            clean.append(trace(index, failed=failed, **{"gen_ai.request.model": model}))
            noisy.append(
                trace(
                    index,
                    failed=failed,
                    **{
                        "gen_ai.request.model": model,
                        "tracemind.failure.span": "tool.parse_json" if failed else "none",
                        "tracemind.failure.kind": "tool" if failed else "none",
                        "tracemind.shape.span_count": "2" if failed else "6",
                        "tracemind.shape.llm_calls": "1" if failed else "3",
                    },
                )
            )

        clean_model = next(
            h for h in rootcause.analyze(clean).hypotheses if h.dimension == "gen_ai.request.model"
        )
        noisy_model = next(
            h for h in rootcause.analyze(noisy).hypotheses if h.dimension == "gen_ai.request.model"
        )
        self.assertAlmostEqual(clean_model.p_value, noisy_model.p_value, places=10)

    def test_a_trace_set_of_only_excluded_dimensions_reports_nothing(self) -> None:
        """And must say so rather than inventing a cause."""
        report = rootcause.analyze(
            [
                trace(
                    index,
                    failed=index < 40,
                    **{"tracemind.failure.span": "tool.x" if index < 40 else "none"},
                )
                for index in range(120)
            ]
        )
        self.assertEqual(report.hypotheses, [])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
