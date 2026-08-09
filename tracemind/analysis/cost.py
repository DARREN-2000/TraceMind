"""Token accounting and cost attribution.

Cost is a first-class signal in TraceMind, not a dashboard afterthought,
because the most common production incident in LLM systems is not an outage —
it is a silent 4x spend increase from a retry loop, a prompt that grew, or a
model fallback that never fell back.

Prices are per 1M tokens in USD and live in a plain table that ships with the
release. Provider-reported cost always wins over the table; the table is the
fallback, and every cost carries a ``tracemind.cost.source`` so nobody has to
guess whether a number was measured or estimated.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ..core import semconv
from ..core.model import Span, SpanKind


@dataclass(frozen=True)
class Price:
    """USD per 1M tokens."""

    input: float
    output: float
    cached_input: float = 0.0


# Representative public list prices (USD / 1M tokens). Deliberately a small,
# auditable table: it is overridable from disk and never silently updated.
PRICES: dict[str, Price] = {
    "gpt-4o": Price(2.50, 10.00, 1.25),
    "gpt-4o-mini": Price(0.15, 0.60, 0.075),
    "gpt-4.1": Price(2.00, 8.00, 0.50),
    "gpt-4.1-mini": Price(0.40, 1.60, 0.10),
    "o3": Price(2.00, 8.00, 0.50),
    "o4-mini": Price(1.10, 4.40, 0.275),
    "claude-3-5-sonnet": Price(3.00, 15.00, 0.30),
    "claude-3-5-haiku": Price(0.80, 4.00, 0.08),
    "claude-3-opus": Price(15.00, 75.00, 1.50),
    "claude-sonnet-4": Price(3.00, 15.00, 0.30),
    "gemini-1.5-pro": Price(1.25, 5.00, 0.3125),
    "gemini-1.5-flash": Price(0.075, 0.30, 0.01875),
    "gemini-2.0-flash": Price(0.10, 0.40, 0.025),
    "mistral-large": Price(2.00, 6.00),
    "llama-3.1-70b": Price(0.35, 0.40),
    "llama-3.1-8b": Price(0.05, 0.08),
    "deepseek-chat": Price(0.27, 1.10, 0.07),
    "qwen2.5-72b": Price(0.35, 0.40),
    "text-embedding-3-small": Price(0.02, 0.0),
    "text-embedding-3-large": Price(0.13, 0.0),
}

_SUFFIX = re.compile(r"[-@](?:\d{4}-\d{2}-\d{2}|\d{8}|v\d+|latest|preview|\d{3,6})$")


def load_price_overrides(path: str | os.PathLike[str]) -> int:
    """Merge a JSON price table from disk. Returns the number of models added.

    Format: ``{"my-model": {"input": 1.0, "output": 3.0, "cached_input": 0.1}}``
    Self-hosted deployments use this to price their own GPU-hour amortization.
    """
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    added = 0
    for model, entry in raw.items():
        PRICES[normalize_model(model)] = Price(
            input=float(entry.get("input", 0.0)),
            output=float(entry.get("output", 0.0)),
            cached_input=float(entry.get("cached_input", 0.0)),
        )
        added += 1
    return added


def normalize_model(model: str) -> str:
    """Strip provider prefixes and dated/versioned suffixes.

    ``azure/gpt-4o-2024-08-06`` and ``openai:gpt-4o`` both price as ``gpt-4o``.
    """
    name = (model or "").strip().lower()
    for sep in ("/", ":"):
        if sep in name:
            name = name.rsplit(sep, 1)[-1]
    previous = None
    while previous != name:
        previous = name
        name = _SUFFIX.sub("", name)
    return name


def lookup_price(model: str) -> Price | None:
    """Exact match, then longest known prefix (handles vendor variants)."""
    name = normalize_model(model)
    if not name:
        return None
    if name in PRICES:
        return PRICES[name]
    candidates = [key for key in PRICES if name.startswith(key)]
    if not candidates:
        return None
    return PRICES[max(candidates, key=len)]


def estimate_cost(
    model: str,
    input_tokens: float = 0,
    output_tokens: float = 0,
    cached_input_tokens: float = 0,
) -> float | None:
    """USD cost for one call, or ``None`` when the model is unpriced.

    ``None`` is intentional: silently returning ``0.0`` for an unknown model
    turns a pricing gap into a fake savings graph.
    """
    price = lookup_price(model)
    if price is None:
        return None
    billable_input = max(0.0, float(input_tokens) - float(cached_input_tokens))
    return (
        billable_input * price.input
        + float(cached_input_tokens) * price.cached_input
        + float(output_tokens) * price.output
    ) / 1_000_000.0


def approx_tokens(text: str) -> int:
    """Cheap tokenizer-free estimate (~4 chars/token, min 1 per word).

    Only used when a provider returns no usage block. Marked as ``estimated``
    on the span so it is never confused with billed usage.
    """
    if not text:
        return 0
    return max(len(text) // 4, len(text.split()))


def price_span(span: Span) -> float | None:
    """Compute and attach cost for a single LLM/embedding span.

    Precedence: explicit provider cost > priced usage > estimate from payload.
    """
    if span.kind not in (SpanKind.LLM, SpanKind.EMBEDDING, SpanKind.RERANK):
        return span.get(semconv.COST_USD)

    reported = span.get(semconv.COST_USD)
    if isinstance(reported, (int, float)) and span.get(semconv.COST_SOURCE):
        return float(reported)

    model = span.get(semconv.LLM_RESPONSE_MODEL) or span.get(semconv.LLM_MODEL) or ""
    input_tokens = span.get(semconv.LLM_INPUT_TOKENS)
    output_tokens = span.get(semconv.LLM_OUTPUT_TOKENS)
    cached = span.get(semconv.LLM_CACHED_INPUT_TOKENS) or 0
    source = "usage"

    if input_tokens is None and output_tokens is None:
        prompt = span.get(semconv.LLM_PROMPT)
        completion = span.get(semconv.LLM_COMPLETION)
        if prompt is None and completion is None:
            return None
        input_tokens = approx_tokens(prompt if isinstance(prompt, str) else "")
        output_tokens = approx_tokens(completion if isinstance(completion, str) else "")
        span.set(semconv.LLM_INPUT_TOKENS, input_tokens)
        span.set(semconv.LLM_OUTPUT_TOKENS, output_tokens)
        source = "estimated"

    cost = estimate_cost(model, input_tokens or 0, output_tokens or 0, cached)
    if cost is None:
        span.set(semconv.COST_SOURCE, "unpriced")
        return None
    span.set(semconv.COST_USD, round(cost, 8))
    span.set(semconv.COST_SOURCE, source)
    return cost


def roll_up(spans: Iterable[Span]) -> dict[str, Any]:
    """Aggregate token and cost totals for a trace."""
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_input_tokens": 0,
        "cost_usd": 0.0,
        "unpriced_calls": 0,
        "llm_calls": 0,
    }
    for span in spans:
        if span.kind not in (SpanKind.LLM, SpanKind.EMBEDDING, SpanKind.RERANK):
            continue
        totals["llm_calls"] += 1
        totals["input_tokens"] += int(span.get(semconv.LLM_INPUT_TOKENS) or 0)
        totals["output_tokens"] += int(span.get(semconv.LLM_OUTPUT_TOKENS) or 0)
        totals["cached_input_tokens"] += int(span.get(semconv.LLM_CACHED_INPUT_TOKENS) or 0)
        cost = price_span(span)
        if cost is None:
            totals["unpriced_calls"] += 1
        else:
            totals["cost_usd"] += cost
    totals["cost_usd"] = round(totals["cost_usd"], 8)
    return totals
