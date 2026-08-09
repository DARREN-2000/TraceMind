"""Statistics tests.

These matter more than most: the entire product claim rests on "we only tell
you something changed when it actually changed". Each test pins a property the
engine depends on, including the false-positive behaviour on identical data.
"""

from __future__ import annotations

import random
import unittest

from tracemind.analysis import stats


class TestDescriptives(unittest.TestCase):
    def test_percentile_endpoints(self) -> None:
        data = list(range(1, 101))
        self.assertAlmostEqual(stats.percentile(data, 0), 1)
        self.assertAlmostEqual(stats.percentile(data, 100), 100)
        self.assertAlmostEqual(stats.percentile(data, 50), 50.5)

    def test_percentile_of_empty_is_zero(self) -> None:
        self.assertEqual(stats.percentile([], 95), 0.0)

    def test_describe_reports_expected_keys(self) -> None:
        summary = stats.describe([1.0, 2.0, 3.0, 4.0])
        for key in ("count", "mean", "p50", "p95", "min", "max", "stdev", "sum"):
            self.assertIn(key, summary)
        self.assertEqual(summary["count"], 4)
        self.assertAlmostEqual(summary["mean"], 2.5)


class TestNormal(unittest.TestCase):
    def test_cdf_known_values(self) -> None:
        self.assertAlmostEqual(stats.normal_cdf(0.0), 0.5, places=6)
        self.assertAlmostEqual(stats.normal_cdf(1.96), 0.975, places=3)
        self.assertAlmostEqual(stats.normal_cdf(-1.96), 0.025, places=3)

    def test_two_sided_p_from_z(self) -> None:
        self.assertAlmostEqual(stats.two_sided_p_from_z(1.96), 0.05, places=3)
        self.assertAlmostEqual(stats.two_sided_p_from_z(0.0), 1.0, places=6)


class TestTests(unittest.TestCase):
    def test_identical_proportions_are_not_significant(self) -> None:
        result = stats.two_proportion_test(50, 100, 50, 100)
        self.assertGreater(result.p_value, 0.9)

    def test_clear_proportion_difference_is_significant(self) -> None:
        result = stats.two_proportion_test(10, 1000, 200, 1000)
        self.assertLess(result.p_value, 1e-6)

    def test_mann_whitney_detects_shift(self) -> None:
        rng = random.Random(1)
        left = [rng.gauss(100, 10) for _ in range(200)]
        right = [rng.gauss(130, 10) for _ in range(200)]
        self.assertLess(stats.mann_whitney_u(left, right).p_value, 0.001)

    def test_mann_whitney_on_same_distribution_is_not_significant(self) -> None:
        rng = random.Random(2)
        left = [rng.gauss(100, 10) for _ in range(300)]
        right = [rng.gauss(100, 10) for _ in range(300)]
        self.assertGreater(stats.mann_whitney_u(left, right).p_value, 0.05)

    def test_false_positive_rate_is_controlled(self) -> None:
        """Run many null comparisons; significant results must stay near alpha."""
        rng = random.Random(99)
        false_positives = 0
        trials = 200
        for _ in range(trials):
            left = [rng.gauss(0, 1) for _ in range(80)]
            right = [rng.gauss(0, 1) for _ in range(80)]
            if stats.mann_whitney_u(left, right).p_value < 0.05:
                false_positives += 1
        self.assertLess(false_positives / trials, 0.12)

    def test_cliffs_delta_bounds(self) -> None:
        self.assertAlmostEqual(stats.cliffs_delta([1, 2, 3], [1, 2, 3]), 0.0, places=6)
        self.assertAlmostEqual(stats.cliffs_delta([1, 2, 3], [10, 11, 12]), -1.0, places=6)

    def test_bootstrap_diff_detects_p95_change(self) -> None:
        rng = random.Random(5)
        left = [rng.gauss(100, 5) for _ in range(200)]
        right = [rng.gauss(100, 5) for _ in range(200)] + [400.0] * 40
        result = stats.bootstrap_diff(left, right, statistic="p95")
        self.assertLess(result.p_value, 0.05)


class TestCorrection(unittest.TestCase):
    def test_benjamini_hochberg_rejects_only_small_p_values(self) -> None:
        p_values = [0.001, 0.008, 0.2, 0.5, 0.9]
        keep = stats.benjamini_hochberg(p_values, fdr=0.05)
        self.assertTrue(keep[0])
        self.assertFalse(keep[3])
        self.assertFalse(keep[4])

    def test_all_null_p_values_are_mostly_rejected(self) -> None:
        keep = stats.benjamini_hochberg([0.4, 0.6, 0.7, 0.95], fdr=0.05)
        self.assertFalse(any(keep))

    def test_empty_input(self) -> None:
        self.assertEqual(stats.benjamini_hochberg([]), [])


class TestIntervals(unittest.TestCase):
    def test_wilson_interval_contains_estimate(self) -> None:
        low, high = stats.wilson_interval(50, 100)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)

    def test_wilson_interval_handles_zero_trials(self) -> None:
        self.assertEqual(stats.wilson_interval(0, 0), (0.0, 1.0))

    def test_wilson_narrows_with_more_data(self) -> None:
        narrow = stats.wilson_interval(500, 1000)
        wide = stats.wilson_interval(5, 10)
        self.assertLess(narrow[1] - narrow[0], wide[1] - wide[0])

    def test_required_sample_size_grows_as_effect_shrinks(self) -> None:
        self.assertGreater(
            stats.required_sample_size(0.9, 0.01), stats.required_sample_size(0.9, 0.10)
        )


class TestDriftMetrics(unittest.TestCase):
    def test_psi_is_zero_for_identical_distributions(self) -> None:
        data = [float(value) for value in range(200)]
        self.assertLess(stats.population_stability_index(data, data), 0.01)

    def test_psi_detects_shift(self) -> None:
        base = [float(value) for value in range(200)]
        shifted = [float(value + 500) for value in range(200)]
        self.assertGreater(stats.population_stability_index(base, shifted), 0.25)

    def test_cusum_finds_level_shift(self) -> None:
        series = [1.0] * 40 + [8.0] * 40
        points = stats.cusum(series)
        self.assertTrue(points)
        self.assertTrue(any(35 <= point <= 55 for point in points))

    def test_cusum_on_flat_series_is_quiet(self) -> None:
        self.assertEqual(stats.cusum([5.0] * 50), [])


if __name__ == "__main__":
    unittest.main()
