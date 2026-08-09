"""Run an eval suite twice and gate the second run against the first.

This is the shape of the CI check: run the same dataset against two versions of
your agent and let the gate decide whether the difference is real.

Run:
    PYTHONPATH=. python3 examples/02_eval_and_gate.py
"""

import random

from tracemind.evals import Dataset, gate, run
from tracemind.store.store import TraceStore

store = TraceStore("evals-example.db")

dataset = Dataset.from_list(
    [
        {
            "id": f"case-{index}",
            "input": f"what is the capital of country {index}?",
            "expected": "paris",
        }
        for index in range(40)
    ],
    name="capitals",
)


def good_agent(case: dict) -> str:
    return "paris"


def regressed_agent(case: dict) -> str:
    # A prompt change that quietly breaks one answer in three.
    return "paris" if random.random() > 0.33 else "i am not sure"


random.seed(3)
baseline = run(
    good_agent, dataset, ["exact_match"], store=store, run_id="baseline", suite="capitals"
)
candidate = run(
    regressed_agent, dataset, ["exact_match"], store=store, run_id="candidate", suite="capitals"
)

print(baseline.summary())
print(candidate.summary())
print()

verdict = gate.evaluate(store, "baseline", "candidate")
print(verdict.markdown())
print()
print("CI would exit with", 0 if verdict.passed else 1)
store.close()
