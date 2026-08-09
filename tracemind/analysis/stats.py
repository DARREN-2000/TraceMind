"""Statistics, implemented from scratch on the stdlib.

Every number TraceMind shows an engineer is a decision input, so the stats have
to be honest:

* Non-parametric tests by default. Latency and cost distributions are heavy
  tailed and multi-modal; a t-test on p95 latency is decoration, not evidence.
* Effect sizes and confidence intervals alongside every p-value. "Significant"
  with a 0.3% effect is noise with good PR.
* Multiple-comparison correction. A root-cause engine that tests 200 dimensions
  will find ~10 "significant" ones at p<0.05 by pure chance, so Benjamini–
  Hochberg FDR control is applied before anything is shown.

No SciPy: the sandboxed collector must install clean anywhere, and the four
tests below are ~200 lines of well-understood mathematics.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass


# --------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------
def normal_cdf(z: float) -> float:
    """Standard normal CDF via the error function."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def normal_sf(z: float) -> float:
    return 1.0 - normal_cdf(z)


def two_sided_p_from_z(z: float) -> float:
    return max(0.0, min(1.0, 2.0 * normal_sf(abs(z))))


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile. ``q`` in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (q / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[int(rank)])
    weight = rank - low
    return float(ordered[low] * (1 - weight) + ordered[high] * weight)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stdev(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1))


def describe(values: Sequence[float]) -> dict[str, float]:
    """The summary block used everywhere in the API and dashboard."""
    values = [float(value) for value in values]
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "stdev": 0.0,
            "min": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
            "sum": 0.0,
        }
    return {
        "count": len(values),
        "mean": mean(values),
        "stdev": stdev(values),
        "min": min(values),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values),
        "sum": sum(values),
    }


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
@dataclass
class TestResult:
    """A statistical verdict, with everything needed to judge it."""

    test: str
    statistic: float
    p_value: float
    effect: float
    effect_name: str
    n_a: int
    n_b: int
    ci_low: float | None = None
    ci_high: float | None = None
    note: str = ""

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def to_dict(self) -> dict[str, object]:
        data = dict(self.__dict__)
        data["significant"] = self.significant
        return data


def mann_whitney_u(a: Sequence[float], b: Sequence[float]) -> TestResult:
    """Two-sided Mann–Whitney U with tie correction and normal approximation.

    The default latency/cost regression test. Distribution-free, so a bimodal
    cache-hit/cache-miss latency profile does not produce a fake verdict. The
    effect size is the rank-biserial correlation, which reads as "probability a
    random B is worse than a random A", rescaled to [-1, 1].
    """
    a = [float(value) for value in a]
    b = [float(value) for value in b]
    n_a, n_b = len(a), len(b)
    if n_a == 0 or n_b == 0:
        return TestResult(
            "mann_whitney_u", 0.0, 1.0, 0.0, "rank_biserial", n_a, n_b, note="empty sample"
        )

    combined = sorted([(value, 0) for value in a] + [(value, 1) for value in b])
    ranks: list[float] = [0.0] * len(combined)
    tie_correction = 0.0
    index = 0
    while index < len(combined):
        end = index
        while end + 1 < len(combined) and combined[end + 1][0] == combined[index][0]:
            end += 1
        average_rank = (index + end) / 2.0 + 1.0
        group_size = end - index + 1
        for position in range(index, end + 1):
            ranks[position] = average_rank
        if group_size > 1:
            tie_correction += group_size**3 - group_size
        index = end + 1

    rank_sum_a = sum(rank for rank, (_, group) in zip(ranks, combined) if group == 0)
    u_a = rank_sum_a - n_a * (n_a + 1) / 2.0
    u_b = n_a * n_b - u_a
    u = min(u_a, u_b)

    total = n_a + n_b
    mu = n_a * n_b / 2.0
    variance = (n_a * n_b / 12.0) * (
        (total + 1) - tie_correction / (total * (total - 1)) if total > 1 else 1.0
    )
    if variance <= 0:
        p_value = 1.0
        z = 0.0
    else:
        z = (u - mu + 0.5) / math.sqrt(variance)  # continuity correction
        p_value = two_sided_p_from_z(z)

    effect = 2.0 * u_a / (n_a * n_b) - 1.0  # rank-biserial correlation
    note = "normal approximation unreliable below n=8 per group" if min(n_a, n_b) < 8 else ""
    return TestResult("mann_whitney_u", u, p_value, effect, "rank_biserial", n_a, n_b, note=note)


def two_proportion_test(successes_a: int, n_a: int, successes_b: int, n_b: int) -> TestResult:
    """Pooled two-proportion z-test with a Wilson-style difference CI.

    Used for pass-rate, error-rate and any binary quality metric.
    """
    if n_a == 0 or n_b == 0:
        return TestResult(
            "two_proportion_z", 0.0, 1.0, 0.0, "rate_diff", n_a, n_b, note="empty sample"
        )
    p_a = successes_a / n_a
    p_b = successes_b / n_b
    pooled = (successes_a + successes_b) / (n_a + n_b)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    if se_pooled == 0:
        z, p_value = 0.0, 1.0
    else:
        z = (p_b - p_a) / se_pooled
        p_value = two_sided_p_from_z(z)
    se_unpooled = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    diff = p_b - p_a
    note = (
        "expected cell count < 5; treat p-value as indicative"
        if min(n_a * pooled, n_b * pooled, n_a * (1 - pooled), n_b * (1 - pooled)) < 5
        else ""
    )
    return TestResult(
        "two_proportion_z",
        z,
        p_value,
        diff,
        "rate_diff",
        n_a,
        n_b,
        ci_low=diff - 1.96 * se_unpooled,
        ci_high=diff + 1.96 * se_unpooled,
        note=note,
    )


def bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    statistic: str = "mean",
    iterations: int = 2000,
    seed: int = 1337,
) -> TestResult:
    """Percentile bootstrap CI for a difference of statistics.

    This is how TraceMind reports "p95 latency moved by X ± Y": there is no
    closed form for a percentile difference, and pretending otherwise is how
    dashboards end up lying about tail latency.
    """
    a = [float(value) for value in a]
    b = [float(value) for value in b]
    if not a or not b:
        return TestResult(
            "bootstrap", 0.0, 1.0, 0.0, f"{statistic}_diff", len(a), len(b), note="empty sample"
        )

    def compute(sample: Sequence[float]) -> float:
        if statistic == "mean":
            return mean(sample)
        if statistic.startswith("p"):
            return percentile(sample, float(statistic[1:]))
        raise ValueError(f"unsupported statistic: {statistic}")

    observed = compute(b) - compute(a)
    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(iterations):
        resample_a = [a[rng.randrange(len(a))] for _ in range(len(a))]
        resample_b = [b[rng.randrange(len(b))] for _ in range(len(b))]
        diffs.append(compute(resample_b) - compute(resample_a))
    ci_low = percentile(diffs, 2.5)
    ci_high = percentile(diffs, 97.5)
    # Two-sided bootstrap p-value: how often the resampled difference crosses 0.
    crossings = sum(1 for diff in diffs if (diff <= 0) if observed > 0) or sum(
        1 for diff in diffs if (diff >= 0) if observed < 0
    )
    p_value = min(1.0, 2.0 * (crossings + 1) / (iterations + 1))
    return TestResult(
        "bootstrap",
        observed,
        p_value,
        observed,
        f"{statistic}_diff",
        len(a),
        len(b),
        ci_low=ci_low,
        ci_high=ci_high,
    )


def benjamini_hochberg(p_values: Sequence[float], fdr: float = 0.05) -> list[bool]:
    """Benjamini–Hochberg FDR control. Returns a keep-mask aligned to input."""
    if not p_values:
        return []
    indexed = sorted(range(len(p_values)), key=lambda i: p_values[i])
    total = len(p_values)
    threshold_index = -1
    for rank, original in enumerate(indexed, start=1):
        if p_values[original] <= fdr * rank / total:
            threshold_index = rank
    keep = [False] * total
    for rank, original in enumerate(indexed, start=1):
        if rank <= threshold_index:
            keep[original] = True
    return keep


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Cliff's delta effect size, computed in O(n log n) via sorted counts."""
    if not a or not b:
        return 0.0
    ordered_a = sorted(a)
    import bisect

    # delta > 0 means values in `a` tend to be larger than values in `b`.
    a_greater = 0
    a_lesser = 0
    for value in b:
        a_greater += len(ordered_a) - bisect.bisect_right(ordered_a, value)
        a_lesser += bisect.bisect_left(ordered_a, value)
    return (a_greater - a_lesser) / (len(a) * len(b))


# --------------------------------------------------------------------------
# Drift / change detection
# --------------------------------------------------------------------------
def population_stability_index(
    baseline: Sequence[float], current: Sequence[float], buckets: int = 10
) -> float:
    """PSI over quantile bins of the baseline.

    Rule of thumb from credit risk, which transfers well to prompt/embedding
    inputs: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 material shift.
    """
    if len(baseline) < buckets or not current:
        return 0.0
    edges = [percentile(baseline, 100.0 * i / buckets) for i in range(1, buckets)]

    def bin_counts(values: Sequence[float]) -> list[int]:
        import bisect

        counts = [0] * (len(edges) + 1)
        for value in values:
            counts[bisect.bisect_right(edges, value)] += 1
        return counts

    base_counts = bin_counts(baseline)
    current_counts = bin_counts(current)
    psi = 0.0
    for base, curr in zip(base_counts, current_counts):
        base_share = max(base / len(baseline), 1e-6)
        curr_share = max(curr / len(current), 1e-6)
        psi += (curr_share - base_share) * math.log(curr_share / base_share)
    return psi


def cusum(
    values: Sequence[float], threshold_sigma: float = 4.0, drift_sigma: float = 0.5
) -> list[int]:
    """Two-sided CUSUM change points.

    CUSUM beats threshold alerts for LLM quality because the failure mode is
    usually a small persistent shift (a prompt tweak costing 3% accuracy), not
    a spike. Thresholds miss those for weeks; CUSUM accumulates the evidence.
    """
    if len(values) < 8:
        return []
    mu = mean(values)
    sigma = stdev(values) or 1e-9
    drift = drift_sigma * sigma
    limit = threshold_sigma * sigma
    high = low = 0.0
    changes: list[int] = []
    for index, value in enumerate(values):
        high = max(0.0, high + (value - mu) - drift)
        low = min(0.0, low + (value - mu) + drift)
        if high > limit or low < -limit:
            changes.append(index)
            high = low = 0.0
    return changes


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval: correct near 0 and 1, unlike the normal approx."""
    if total == 0:
        return 0.0, 1.0
    phat = successes / total
    denominator = 1 + z**2 / total
    centre = phat + z**2 / (2 * total)
    spread = z * math.sqrt(phat * (1 - phat) / total + z**2 / (4 * total**2))
    return max(0.0, (centre - spread) / denominator), min(1.0, (centre + spread) / denominator)


def required_sample_size(baseline_rate: float, detectable_effect: float, power: float = 0.8) -> int:
    """Per-group n to detect an absolute rate change at 95% confidence.

    Surfaced by the CI gate so a "no regression detected" verdict is never
    confused with "we did not have enough cases to tell".
    """
    if detectable_effect <= 0:
        return 0
    z_alpha = 1.959963985
    z_beta = 0.8416212336 if abs(power - 0.8) < 1e-9 else 1.2815515655
    p1 = min(max(baseline_rate, 1e-6), 1 - 1e-6)
    p2 = min(max(p1 + detectable_effect, 1e-6), 1 - 1e-6)
    pooled = (p1 + p2) / 2
    numerator = (
        z_alpha * math.sqrt(2 * pooled * (1 - pooled))
        + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    return int(math.ceil(numerator / (p2 - p1) ** 2))
