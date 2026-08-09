"""Instrument a small agent end to end, then ask why it failed.

Run:
    PYTHONPATH=. python3 examples/01_instrument_an_agent.py
    python3 -m tracemind.cli --db example.db rootcause --outcome error

The agent here is fake so the example runs offline, but the instrumentation is
exactly what you would write around a real one.
"""

import random

import tracemind

random.seed(11)

tracemind.configure(
    service="support-agent",
    environment="dev",
    release="2026.8.0",
    exporter="sqlite",
    db="example.db",
)

QUESTIONS = [
    "where is my order",
    "how do I reset my password",
    "cancel my subscription",
    "why was I charged twice",
]


def retrieve(question: str) -> list[str]:
    with tracemind.span("retriever.search", kind="retriever") as span:
        span.set("retrieval.query", question)
        span.set("retrieval.top_k", 5)
        return [f"doc about {question}"] * 3


def parse(payload: str) -> dict:
    with tracemind.span("tool.parse_json", kind="tool"):
        if "charged" in payload:
            # The planted failure: the model returns prose for billing questions.
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return {"answer": payload}


def answer(question: str) -> dict | None:
    with tracemind.span("agent.answer_question", kind="agent") as root:
        root.set("tracemind.input", question)
        docs = retrieve(question)

        # Long-context questions get routed to the cheaper model. This is the
        # kind of routing decision that quietly causes a quality regression.
        model = "gpt-4o-mini" if len(docs) > 2 else "gpt-4o"
        completion = f"answer for {question}"

        tracemind.record_llm(
            name=f"llm.{model}",
            model=model,
            provider="openai",
            prompt=question,
            completion=completion,
            input_tokens=random.randint(400, 3000),
            output_tokens=random.randint(60, 400),
            prompt_version="7",
            prompt_id="support.answer",
            duration_ms=random.uniform(300, 2200),
        )

        try:
            return parse(completion if "charged" not in question else "charged prose")
        except ValueError:
            raise


for index in range(80):
    question = random.choice(QUESTIONS)
    try:
        answer(question)
    except ValueError:
        pass  # the tracer already recorded the failure

tracemind.flush()
print("wrote example.db - now run:")
print("  python3 -m tracemind.cli --db example.db rootcause --outcome error")
print("  python3 -m tracemind.cli --db example.db serve")
