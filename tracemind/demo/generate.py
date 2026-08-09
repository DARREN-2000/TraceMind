"""Synthetic workload generator.

A demo that just makes random spans proves nothing. This generator simulates a
plausible production RAG agent over several days and *plants a specific,
non-obvious regression* so the root-cause engine has something real to find:

    On day 3, a 40% traffic slice is migrated to a cheaper model, and that
    slice's JSON-mode prompt is left unchanged. Failures rise, but not
    uniformly — only long-context requests in that slice break, with
    ``parse`` and ``context_length`` errors. Overall error rate moves from
    ~4% to ~9%, which is exactly the kind of change a dashboard shows and
    cannot explain.

A correct engine should surface the model/release slice, note that model and
prompt version are confounded, and blame the ``parse_json`` span rather than
the agent root. That is the demo's whole point: it is a falsifiable test of
the product's central claim.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracemind.analysis.cost import estimate_cost
from tracemind.core import semconv
from tracemind.core.ids import new_span_id, new_trace_id
from tracemind.core.model import Span, SpanKind, Status
from tracemind.store.store import TraceStore

QUESTIONS = [
    "What is our refund policy for annual plans?",
    "Summarize the Q3 incident review",
    "Which customers churned last month and why?",
    "Draft a reply to the security questionnaire",
    "How do I rotate the signing keys?",
    "Compare our pricing to the competition",
    "What changed in the v4 API?",
    "Explain the outage on the 14th to a customer",
    "List open P1 bugs owned by the platform team",
    "What is the SLA for enterprise support?",
]

TOOLS = ["search_docs", "lookup_customer", "run_sql", "send_email", "parse_json"]


def _span(
    name: str,
    kind: str,
    trace_id: str,
    parent: str | None,
    start: float,
    duration_s: float,
    attributes: dict[str, Any],
    *,
    service: str,
    environment: str,
    release: str,
    session_id: str,
    user_id: str,
    status: str = Status.OK,
    message: str | None = None,
) -> Span:
    return Span(
        name=name,
        kind=kind,
        trace_id=trace_id,
        span_id=new_span_id(),
        parent_span_id=parent,
        start_time=start,
        end_time=start + duration_s,
        status=status,
        status_message=message,
        attributes=attributes,
        service=service,
        environment=environment,
        release=release,
        session_id=session_id,
        user_id=user_id,
    )


def _make_trace(
    rng: random.Random,
    started: float,
    *,
    release: str,
    model: str,
    prompt_version: int,
    long_context: bool,
    degraded: bool,
) -> list[Span]:
    """Build one realistic agent trace: retrieve → reason → tool loop → answer."""
    trace_id = new_trace_id()
    service = "support-agent"
    environment = "prod"
    session_id = f"sess-{rng.randint(1, 400)}"
    user_id = f"user-{rng.randint(1, 900)}"
    tenant = rng.choice(["acme", "globex", "initech", "umbrella"])
    question = rng.choice(QUESTIONS)

    common = dict(
        service=service,
        environment=environment,
        release=release,
        session_id=session_id,
        user_id=user_id,
    )

    spans: list[Span] = []
    cursor = started
    root_id = new_span_id()

    # retrieval
    retrieval_ms = rng.gauss(120, 40) + (260 if long_context else 0)
    retrieval_ms = max(20.0, retrieval_ms)
    doc_count = rng.randint(8, 24) if long_context else rng.randint(3, 9)
    spans.append(
        _span(
            "retriever.search",
            SpanKind.RETRIEVER,
            trace_id,
            root_id,
            cursor,
            retrieval_ms / 1000.0,
            {
                semconv.RETRIEVAL_QUERY: question,
                semconv.RETRIEVAL_TOP_K: doc_count,
                semconv.RETRIEVAL_DOC_COUNT: doc_count,
                semconv.RETRIEVAL_MAX_SCORE: round(rng.uniform(0.62, 0.95), 3),
                semconv.RETRIEVAL_MEAN_SCORE: round(rng.uniform(0.40, 0.78), 3),
                semconv.RETRIEVAL_INDEX: "docs-v3",
                "tracemind.tenant": tenant,
            },
            **common,
        )
    )
    cursor += retrieval_ms / 1000.0

    # planning LLM call
    input_tokens = int(rng.gauss(1400, 350)) + (5200 if long_context else 0)
    input_tokens = max(200, input_tokens)
    output_tokens = max(30, int(rng.gauss(240, 90)))
    llm_ms = 380 + input_tokens * 0.045 + output_tokens * 6.5 + rng.gauss(0, 120)
    llm_ms = max(120.0, llm_ms)
    cost = estimate_cost(model, input_tokens, output_tokens)
    spans.append(
        _span(
            f"llm.{model}",
            SpanKind.LLM,
            trace_id,
            root_id,
            cursor,
            llm_ms / 1000.0,
            {
                semconv.LLM_SYSTEM: "openai",
                semconv.LLM_MODEL: model,
                semconv.LLM_RESPONSE_MODEL: model,
                semconv.LLM_TEMPERATURE: 0.2,
                semconv.LLM_INPUT_TOKENS: input_tokens,
                semconv.LLM_OUTPUT_TOKENS: output_tokens,
                semconv.LLM_FINISH_REASON: "stop",
                semconv.LLM_PROMPT: f"Answer using the retrieved context.\n\nQ: {question}",
                semconv.LLM_COMPLETION: '{"answer": "...", "citations": [1, 2]}',
                semconv.COST_USD: cost,
                semconv.PROMPT_VERSION: prompt_version,
                semconv.PROMPT_ID: "support.answer",
                "tracemind.tenant": tenant,
            },
            **common,
        )
    )
    cursor += llm_ms / 1000.0

    # tool loop
    failed = False
    error_class = None
    tool_count = rng.randint(1, 3) + (2 if long_context else 0)
    for index in range(tool_count):
        tool = rng.choice(TOOLS[:-1])
        tool_ms = max(8.0, rng.gauss(90, 45))
        tool_failed = rng.random() < 0.012
        spans.append(
            _span(
                f"tool.{tool}",
                SpanKind.TOOL,
                trace_id,
                root_id,
                cursor,
                tool_ms / 1000.0,
                {
                    semconv.TOOL_NAME: tool,
                    semconv.TOOL_INPUT: question[:80],
                    semconv.AGENT_STEP: index,
                    semconv.ERROR_CLASS: "upstream_5xx" if tool_failed else None,
                    "tracemind.tenant": tenant,
                },
                status=Status.ERROR if tool_failed else Status.OK,
                message="HTTP 503 from upstream service" if tool_failed else None,
                **common,
            )
        )
        cursor += tool_ms / 1000.0
        if tool_failed:
            failed = True
            error_class = "upstream_5xx"
            break

    # structured-output parsing — where the planted regression lands
    if not failed:
        parse_ms = max(1.0, rng.gauss(6, 2))
        # Baseline parse failure rate is low. In the degraded slice, the cheaper
        # model plus an unchanged JSON prompt breaks long-context requests.
        parse_fail_probability = 0.008
        if degraded and long_context:
            parse_fail_probability = 0.42
        elif degraded:
            parse_fail_probability = 0.06
        parse_failed = rng.random() < parse_fail_probability
        if parse_failed:
            error_class = "context_length" if long_context and rng.random() < 0.4 else "parse"
        spans.append(
            _span(
                "tool.parse_json",
                SpanKind.TOOL,
                trace_id,
                root_id,
                cursor,
                parse_ms / 1000.0,
                {
                    semconv.TOOL_NAME: "parse_json",
                    semconv.ERROR_CLASS: error_class if parse_failed else None,
                    "tracemind.tenant": tenant,
                },
                status=Status.ERROR if parse_failed else Status.OK,
                message=(
                    "JSONDecodeError: Expecting value: line 1 column 1"
                    if parse_failed and error_class == "parse"
                    else ("context length exceeded for model" if parse_failed else None)
                ),
                **common,
            )
        )
        cursor += parse_ms / 1000.0
        failed = failed or parse_failed

    # occasional provider-side failures, independent of the regression
    if not failed and rng.random() < 0.011:
        failed = True
        error_class = rng.choice(["rate_limit", "timeout", "network"])
        wait = {"rate_limit": 0.9, "timeout": 30.0, "network": 0.4}[error_class]
        spans.append(
            _span(
                f"llm.{model}",
                SpanKind.LLM,
                trace_id,
                root_id,
                cursor,
                wait,
                {
                    semconv.LLM_MODEL: model,
                    semconv.LLM_SYSTEM: "openai",
                    semconv.ERROR_CLASS: error_class,
                    semconv.RETRY_COUNT: rng.randint(1, 3),
                    "tracemind.tenant": tenant,
                },
                status=Status.ERROR,
                message=f"provider error: {error_class}",
                **common,
            )
        )
        cursor += wait

    root = Span(
        name="agent.answer_question",
        kind=SpanKind.AGENT,
        trace_id=trace_id,
        span_id=root_id,
        parent_span_id=None,
        start_time=started,
        end_time=cursor,
        status=Status.ERROR if failed else Status.OK,
        status_message=f"agent failed: {error_class}" if failed else None,
        attributes={
            "tracemind.input": question,
            "tracemind.tenant": tenant,
            semconv.PROMPT_VERSION: prompt_version,
            semconv.PROMPT_ID: "support.answer",
            semconv.ERROR_CLASS: error_class,
            "tracemind.context.long": long_context,
        },
        service=service,
        environment=environment,
        release=release,
        session_id=session_id,
        user_id=user_id,
    )
    return [root, *spans]


def generate(args: argparse.Namespace) -> int:
    rng = random.Random(getattr(args, "seed", 7))
    db = getattr(args, "db", "tracemind.db")
    total = getattr(args, "traces", 600)

    if getattr(args, "reset", False):
        for suffix in ("", "-wal", "-shm"):
            path = db + suffix
            if os.path.exists(path):
                os.remove(path)

    store = TraceStore(db)
    now = time.time()
    window_s = 5 * 24 * 3600
    cutover = now - 2 * 24 * 3600  # the regression ships two days ago

    batch: list[Span] = []
    written = 0
    for index in range(total):
        started = now - window_s + (window_s * index / total) + rng.uniform(-30, 30)
        after_cutover = started >= cutover
        # 40% of traffic moves to the cheap model after the cutover.
        in_slice = rng.random() < 0.40
        degraded = after_cutover and in_slice
        model = "gpt-4o-mini" if degraded else "gpt-4o"
        release = "2026.7.3" if after_cutover else "2026.7.2"
        prompt_version = 7 if degraded else 6
        long_context = rng.random() < 0.22

        batch.extend(
            _make_trace(
                rng,
                started,
                release=release,
                model=model,
                prompt_version=prompt_version,
                long_context=long_context,
                degraded=degraded,
            )
        )
        if len(batch) >= 400:
            written += store.write_spans(batch)
            batch = []
    if batch:
        written += store.write_spans(batch)

    stats = store.stats()
    store.close()

    print(f"generated {total} traces ({written} spans) into {db}")
    print(
        f"  error rate {stats['error_rate']:.1%}   "
        f"p95 {stats['p95_duration_ms']:.0f} ms   "
        f"spend ${stats['cost_usd']:.2f}"
    )
    print("\nnext:")
    print("  tracemind rootcause --outcome error")
    print("  tracemind drift 2026.7.2 2026.7.3")
    print("  tracemind serve")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a demo workload")
    parser.add_argument("--db", default="tracemind.db")
    parser.add_argument("--traces", type=int, default=600)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--reset", action="store_true")
    return generate(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
