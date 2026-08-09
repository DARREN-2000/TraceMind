"""Scorers, datasets, the eval runner, and the CI regression gate.

The gate tests are the important ones: a gate that blocks on noise gets
disabled in week two, and a gate that never blocks is decoration. Both
failure modes are asserted against here.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
import unittest

from tracemind.evals import dataset as dataset_mod
from tracemind.evals import gate as gate_mod
from tracemind.evals import runner, scorers
from tracemind.store.store import TraceStore


class TestScorers(unittest.TestCase):
    def test_exact_match_normalizes_whitespace_and_case(self) -> None:
        result = scorers.exact_match("  Hello   World ", {"expected": "hello world"})
        self.assertEqual(result.score, 1.0)
        self.assertTrue(result.passed)

    def test_exact_match_reports_the_mismatch(self) -> None:
        result = scorers.exact_match("blue", {"expected": "red"})
        self.assertEqual(result.score, 0.0)
        self.assertIn("red", result.explanation)

    def test_contains_is_partial_credit(self) -> None:
        case = {"must_contain": ["alpha", "beta", "gamma"]}
        self.assertAlmostEqual(scorers.contains("alpha and beta", case).score, 2 / 3)

    def test_not_contains_is_a_guardrail(self) -> None:
        case = {"must_not_contain": ["ssn"]}
        self.assertEqual(scorers.not_contains("here is the SSN", case).score, 0.0)
        self.assertEqual(scorers.not_contains("nothing sensitive", case).score, 1.0)

    def test_json_valid_accepts_fenced_json(self) -> None:
        output = '```json\n{"answer": 42}\n```'
        self.assertEqual(scorers.json_valid(output, {}).score, 1.0)

    def test_json_valid_rejects_prose(self) -> None:
        result = scorers.json_valid("Sure! Here is your answer.", {})
        self.assertEqual(result.score, 0.0)
        self.assertIn("invalid JSON", result.explanation)

    def test_json_valid_checks_required_keys(self) -> None:
        case = {"schema": {"required": ["a", "b"]}}
        self.assertAlmostEqual(scorers.json_valid('{"a": 1}', case).score, 0.5)

    def test_json_valid_penalizes_wrong_types(self) -> None:
        case = {"schema": {"required": ["a"], "types": {"a": "number"}}}
        self.assertAlmostEqual(scorers.json_valid('{"a": "one"}', case).score, 0.5)

    def test_numeric_tolerance_picks_the_closest_number(self) -> None:
        case = {"expected": 100, "tolerance": 0.05}
        self.assertEqual(scorers.numeric_tolerance("about 98 or 400", case).score, 1.0)
        self.assertEqual(scorers.numeric_tolerance("about 400", case).score, 0.0)

    def test_numeric_tolerance_with_no_number(self) -> None:
        self.assertEqual(scorers.numeric_tolerance("no digits", {"expected": 5}).score, 0.0)

    def test_token_f1_rewards_paraphrase_over_nonsense(self) -> None:
        case = {"expected": "the capital of france is paris"}
        good = scorers.token_f1("paris is the capital of france", case).score
        bad = scorers.token_f1("bananas are yellow", case).score
        self.assertGreater(good, 0.9)
        self.assertEqual(bad, 0.0)

    def test_latency_and_cost_budgets_read_observed_metrics(self) -> None:
        case = {
            "latency_budget_ms": 1000,
            "cost_budget_usd": 0.01,
            "_observed": {"duration_ms": 2500, "cost_usd": 0.001},
        }
        self.assertEqual(scorers.latency_budget(None, case).score, 0.0)
        self.assertEqual(scorers.cost_budget(None, case).score, 1.0)

    def test_budgets_pass_when_not_declared(self) -> None:
        self.assertEqual(scorers.latency_budget(None, {}).score, 1.0)

    def test_no_error_scorer(self) -> None:
        self.assertEqual(scorers.no_error(None, {"_observed": {"error": "boom"}}).score, 0.0)
        self.assertEqual(scorers.no_error(None, {"_observed": {}}).score, 1.0)

    def test_registry_lookup(self) -> None:
        self.assertIn("exact_match", scorers.available())
        self.assertIs(scorers.get("exact_match"), scorers.exact_match)

    def test_unknown_scorer_raises_a_clear_error(self) -> None:
        with self.assertRaises(KeyError):
            scorers.get("no_such_scorer")

    def test_llm_judge_uses_the_supplied_completion_fn(self) -> None:
        judge = scorers.LLMJudge(complete=lambda prompt: "SCORE: 0.9\nWHY: grounded and complete")
        result = judge("an answer", {"expected": "an answer", "id": "c1"})
        self.assertAlmostEqual(result.score, 0.9)
        self.assertIn("grounded", result.explanation)

    def test_llm_judge_flags_an_unstable_judge(self) -> None:
        answers = iter(["SCORE: 0.95", "SCORE: 0.2", "SCORE: 0.9"])
        judge = scorers.LLMJudge(complete=lambda prompt: next(answers), samples=3)
        result = judge("x", {"id": "c1"})
        self.assertIn("unstable judge", result.explanation)

    def test_llm_judge_degrades_gracefully_on_bad_output(self) -> None:
        judge = scorers.LLMJudge(complete=lambda prompt: "I think it's fine")
        result = judge("x", {"id": "c1"})
        self.assertFalse(result.passed)


class TestDataset(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = [{"id": f"c{i}", "input": f"q{i}", "expected": f"a{i}"} for i in range(10)]

    def test_ids_are_assigned_when_missing(self) -> None:
        data = dataset_mod.Dataset.from_list([{"input": "q"}])
        self.assertTrue(data[0]["id"])

    def test_jsonl_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "cases.jsonl")
            dataset_mod.Dataset.from_list(self.cases, name="suite").save(path)
            loaded = dataset_mod.Dataset.from_jsonl(path)
            self.assertEqual(len(loaded), 10)
            self.assertEqual(loaded[3]["expected"], "a3")

    def test_csv_loading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "cases.csv")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("id,input,expected\nc1,q1,a1\nc2,q2,a2\n")
            loaded = dataset_mod.Dataset.load(path)
            self.assertEqual(len(loaded), 2)

    def test_fingerprint_is_stable_and_content_sensitive(self) -> None:
        first = dataset_mod.Dataset.from_list(self.cases).fingerprint()
        same = dataset_mod.Dataset.from_list(list(self.cases)).fingerprint()
        changed = dataset_mod.Dataset.from_list(
            self.cases[:-1] + [{"id": "c9", "input": "different", "expected": "a9"}]
        ).fingerprint()
        self.assertEqual(first, same)
        self.assertNotEqual(first, changed)

    def test_sample_is_deterministic(self) -> None:
        data = dataset_mod.Dataset.from_list(self.cases)
        first = [case["id"] for case in data.sample(4, seed=42)]
        second = [case["id"] for case in data.sample(4, seed=42)]
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)

    def test_split_is_disjoint_and_complete(self) -> None:
        left, right = dataset_mod.Dataset.from_list(self.cases).split(0.7)
        ids_left = {case["id"] for case in left}
        ids_right = {case["id"] for case in right}
        self.assertFalse(ids_left & ids_right)
        self.assertEqual(len(ids_left | ids_right), 10)

    def test_filter_by_field(self) -> None:
        cases = [{"id": "a", "lang": "en"}, {"id": "b", "lang": "de"}]
        filtered = dataset_mod.Dataset.from_list(cases).filter(lang="de")
        self.assertEqual(len(filtered), 1)


class EvalRunTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.directory.name, "evals.db")
        self.store = TraceStore(self.db)
        self.dataset = dataset_mod.Dataset.from_list(
            [{"id": f"c{i}", "input": f"question {i}", "expected": "paris"} for i in range(40)]
        )

    def tearDown(self) -> None:
        self.store.close()
        try:
            self.directory.cleanup()
        except PermissionError:
            pass

    def run_suite(self, target, run_id: str):
        return runner.run(
            target,
            self.dataset,
            ["exact_match"],
            store=self.store,
            run_id=run_id,
            concurrency=2,
            suite="qa",
        )


class TestRunner(EvalRunTestCase):
    def test_perfect_target_scores_one(self) -> None:
        report = self.run_suite(lambda case: "paris", "run-perfect")
        self.assertEqual(report.pass_rate, 1.0)
        self.assertEqual(report.mean_score, 1.0)
        self.assertEqual(len(report.outcomes), 40)

    def test_failing_cases_are_captured_not_fatal(self) -> None:
        def flaky(case):
            if case["id"] in ("c1", "c2"):
                raise RuntimeError("model exploded")
            return "paris"

        report = self.run_suite(flaky, "run-flaky")
        self.assertEqual(len(report.outcomes), 40)
        self.assertAlmostEqual(report.error_rate, 2 / 40)
        self.assertLess(report.pass_rate, 1.0)

    def test_results_are_persisted_and_queryable(self) -> None:
        self.run_suite(lambda case: "paris", "run-persist")
        rows = self.store.eval_scores("run-persist")
        self.assertEqual(len(rows), 40)
        runs = {row["run_id"] for row in self.store.list_runs()}
        self.assertIn("run-persist", runs)

    def test_traces_are_recorded_for_every_case(self) -> None:
        self.run_suite(lambda case: "paris", "run-traces")
        traces = self.store.query_traces(run_id="run-traces", limit=100)
        self.assertEqual(len(traces), 40)

    def test_report_serializes_and_summarizes(self) -> None:
        report = self.run_suite(lambda case: "paris", "run-json")
        payload = report.to_dict()
        self.assertEqual(payload["run_id"], "run-json")
        self.assertIn("pass_rate", payload)
        self.assertIn("run-json", report.summary())

    def test_dataset_fingerprint_is_stored_with_the_run(self) -> None:
        report = self.run_suite(lambda case: "paris", "run-fp")
        stored = {row["run_id"]: row for row in self.store.list_runs()}["run-fp"]
        metadata = json.loads(stored["metadata"])
        self.assertEqual(metadata["dataset_fingerprint"], report.dataset_fingerprint)


class TestGate(EvalRunTestCase):
    def test_identical_runs_pass(self) -> None:
        self.run_suite(lambda case: "paris", "base")
        self.run_suite(lambda case: "paris", "cand")
        verdict = gate_mod.evaluate(self.store, "base", "cand")
        self.assertTrue(verdict.passed, verdict.reasons)

    def test_large_quality_regression_blocks(self) -> None:
        rng = random.Random(4)
        self.run_suite(lambda case: "paris", "base2")
        self.run_suite(lambda case: "paris" if rng.random() > 0.5 else "london", "cand2")
        verdict = gate_mod.evaluate(self.store, "base2", "cand2")
        self.assertFalse(verdict.passed)
        self.assertTrue(any("pass rate" in reason for reason in verdict.reasons))

    def test_tiny_regression_does_not_block(self) -> None:
        """One extra failure in 40 cases is noise, not a regression."""
        self.run_suite(lambda case: "paris", "base3")
        self.run_suite(lambda case: "london" if case["id"] == "c7" else "paris", "cand3")
        verdict = gate_mod.evaluate(self.store, "base3", "cand3")
        self.assertTrue(verdict.passed, verdict.reasons)

    def test_missing_run_fails_loudly(self) -> None:
        self.run_suite(lambda case: "paris", "base4")
        verdict = gate_mod.evaluate(self.store, "base4", "does-not-exist")
        self.assertFalse(verdict.passed)
        self.assertTrue(any("missing" in reason for reason in verdict.reasons))

    def test_different_datasets_are_rejected(self) -> None:
        self.run_suite(lambda case: "paris", "base5")
        other = dataset_mod.Dataset.from_list(
            [{"id": f"x{i}", "input": "different", "expected": "paris"} for i in range(40)]
        )
        runner.run(
            lambda case: "paris",
            other,
            ["exact_match"],
            store=self.store,
            run_id="cand5",
            concurrency=2,
            suite="qa",
        )
        verdict = gate_mod.evaluate(self.store, "base5", "cand5")
        self.assertFalse(verdict.passed)
        self.assertTrue(any("dataset" in reason for reason in verdict.reasons))

    def test_verdict_renders_markdown_for_a_pr_comment(self) -> None:
        self.run_suite(lambda case: "paris", "base6")
        self.run_suite(lambda case: "paris", "cand6")
        markdown = gate_mod.evaluate(self.store, "base6", "cand6").markdown()
        self.assertIn("TraceMind", markdown)

    def test_verdict_serializes(self) -> None:
        self.run_suite(lambda case: "paris", "base7")
        self.run_suite(lambda case: "paris", "cand7")
        payload = gate_mod.evaluate(self.store, "base7", "cand7").to_dict()
        self.assertIn("passed", payload)
        self.assertIn("drift", payload)

    def test_policy_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "policy.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"max_pass_rate_drop": 0.0, "unknown_key": 1}, handle)
            policy = gate_mod.GatePolicy.from_file(path)
            self.assertEqual(policy.max_pass_rate_drop, 0.0)


if __name__ == "__main__":
    unittest.main()
