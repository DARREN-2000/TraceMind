"""Replay a failed trace, then ask what a different model would have done.

Run:
    python3 examples/01_instrument_an_agent.py     # produces example.db
    PYTHONPATH=. python3 examples/03_counterfactual_replay.py
"""

from tracemind.replay import Mutation, replay, replay_many
from tracemind.store.store import TraceStore

store = TraceStore("example.db")
failed = store.query_traces(status="error", limit=20)
if not failed:
    raise SystemExit("no failed traces - run examples/01_instrument_an_agent.py first")


def agent(inputs, session):
    """The same agent logic, but every external call goes through the session.

    Anything you route through ``session`` is served from the recording; the
    retrieval step is left out here because its result is already baked into the
    recorded prompt.
    """
    return session.llm("llm.gpt-4o-mini", str(inputs))


# 1. Deterministic replay: no live calls, no cost, byte-identical output.
diff = replay(store, failed[0].trace_id, agent)
print(diff.summary())


# 2. Counterfactual: what if this had run on the larger model?
def fake_gpt4o(prompt, options):
    return '{"answer": "here you go"}'


report = replay_many(
    store,
    [trace.trace_id for trace in failed],
    agent,
    Mutation(model="gpt-4o"),
    live_llm=fake_gpt4o,
)
print()
print("mutation:      ", report["mutation"])
print("replayed:      ", report["replayed"])
print("outputs moved: ", report["changed"], f"({report['changed_share']:.0%})")
print("would fix:     ", len(report["fixed"]), "traces")
print("newly broken:  ", len(report["newly_broken"]), "traces")
store.close()
