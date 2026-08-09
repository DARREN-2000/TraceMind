"""LiteLLM instrumentation.

LiteLLM is a module-level function API (``litellm.completion(...)``) rather
than a client object, so the wrapping strategy differs from the OpenAI and
Anthropic integrations. Two entry points are offered, and the difference
between them is a deliberate honesty about blast radius:

* :func:`wrap` returns an instrumented callable. Nothing global changes. This
  is the recommended form.
* :func:`instrument` patches ``litellm.completion`` in place, because with a
  module-level API there is often no single call site to wrap - the calls are
  scattered across a codebase you may not own. It is opt-in, idempotent, and
  reversible via :func:`uninstrument`, and it refuses to double-wrap.

LiteLLM normalises every provider to the OpenAI response shape, so the
recording logic is shared with the OpenAI integration rather than duplicated.
One useful extra: LiteLLM reports its own cost estimate, which is captured as
a provider-sourced cost so TraceMind does not have to guess prices for the
long tail of models it has no price table for.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from ..core import semconv
from ..core.model import SpanKind
from ..sdk.tracer import Tracer, get_tracer
from .openai import _messages_to_text

_ORIGINAL: Callable | None = None


def _provider_of(model: str) -> str:
    """LiteLLM encodes the provider in the model string: ``anthropic/claude-3``."""
    text = str(model or "")
    if "/" in text:
        return text.split("/", 1)[0]
    if text.startswith("claude"):
        return "anthropic"
    if text.startswith(("gpt", "o1", "o3", "o4")):
        return "openai"
    if text.startswith("gemini"):
        return "google"
    return "litellm"


def _record(span: Any, response: Any, tracer: Tracer) -> None:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is not None:
        get = (
            usage.get
            if isinstance(usage, dict)
            else lambda key, default=0: getattr(usage, key, default)
        )
        span.set(semconv.LLM_INPUT_TOKENS, get("prompt_tokens", 0) or 0)
        span.set(semconv.LLM_OUTPUT_TOKENS, get("completion_tokens", 0) or 0)

    span.set(semconv.LLM_RESPONSE_MODEL, getattr(response, "model", None))

    choices = getattr(response, "choices", None) or []
    if choices:
        choice = choices[0]
        span.set(semconv.LLM_FINISH_REASON, getattr(choice, "finish_reason", None))
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None) if message else None
        if content:
            span.set(semconv.LLM_COMPLETION, content)
        tool_calls = getattr(message, "tool_calls", None) if message else None
        if tool_calls:
            names = []
            for call in tool_calls:
                function = getattr(call, "function", None)
                names.append(getattr(function, "name", "") if function else "")
            span.set("gen_ai.response.tool_calls", [name for name in names if name])

    # Prefer LiteLLM's own cost figure when present: it knows prices for models
    # TraceMind has never heard of, and a measured cost always beats an
    # estimated one. Falls back to the local price table otherwise.
    hidden = getattr(response, "_hidden_params", None) or {}
    reported = None
    if isinstance(hidden, dict):
        reported = hidden.get("response_cost")
    if reported is None:
        reported = getattr(response, "response_cost", None)
    if isinstance(reported, (int, float)) and reported > 0:
        span.set(semconv.COST_USD, float(reported))
        span.set(semconv.COST_SOURCE, "litellm")
    else:
        tracer.price(span)


def wrap(completion: Callable, tracer: Tracer | None = None) -> Callable:
    """Return an instrumented version of ``litellm.completion``.

    The wrapper never suppresses an exception from the wrapped call and never
    raises one of its own.
    """
    resolved = tracer or get_tracer()

    def traced_completion(*args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model", "unknown")
        streaming = bool(kwargs.get("stream"))
        attributes = {
            semconv.LLM_SYSTEM: _provider_of(model),
            semconv.LLM_MODEL: model,
            semconv.LLM_STREAM: streaming,
        }
        for key, attribute in (
            ("temperature", semconv.LLM_TEMPERATURE),
            ("top_p", semconv.LLM_TOP_P),
            ("max_tokens", semconv.LLM_MAX_TOKENS),
        ):
            if kwargs.get(key) is not None:
                attributes[attribute] = kwargs[key]

        span_cm = resolved.span(f"llm.{model}", SpanKind.LLM, attributes)
        span = span_cm.__enter__()
        try:
            span.set(semconv.LLM_PROMPT, _messages_to_text(kwargs.get("messages")))
        except Exception:
            pass

        began = time.time()
        try:
            response = completion(*args, **kwargs)
        except Exception as exc:
            span_cm.__exit__(type(exc), exc, exc.__traceback__)
            raise

        if streaming:
            from .openai import _StreamProxy

            return _StreamProxy(response, span, span_cm, began, resolved)

        try:
            _record(span, response, resolved)
        except Exception:
            pass
        span_cm.__exit__(None, None, None)
        return response

    traced_completion.__name__ = getattr(completion, "__name__", "completion")
    traced_completion.__doc__ = getattr(completion, "__doc__", None)
    traced_completion.__tracemind_wrapped__ = True  # type: ignore[attr-defined]
    return traced_completion


def instrument(module: Any = None, tracer: Tracer | None = None) -> Any:
    """Patch ``litellm.completion`` in place. Idempotent and reversible."""
    global _ORIGINAL
    if module is None:
        import litellm as module  # type: ignore[no-redef]

    current = getattr(module, "completion", None)
    if current is None:
        raise AttributeError("this module has no 'completion' function to instrument")
    if getattr(current, "__tracemind_wrapped__", False):
        return module  # already instrumented; double-wrapping would double-count

    _ORIGINAL = current
    module.completion = wrap(current, tracer=tracer)
    return module


def uninstrument(module: Any = None) -> Any:
    """Restore the original ``litellm.completion``."""
    global _ORIGINAL
    if module is None:
        import litellm as module  # type: ignore[no-redef]
    if _ORIGINAL is not None:
        module.completion = _ORIGINAL
        _ORIGINAL = None
    return module
