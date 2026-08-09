"""OpenAI-compatible client instrumentation.

Works with any client that exposes the OpenAI ``chat.completions.create``
shape — OpenAI, Azure OpenAI, Together, Groq, Fireworks, vLLM, Ollama's
compat endpoint, LiteLLM. That covers the overwhelming majority of real
deployments with one wrapper instead of one adapter per vendor.

Design rules:

* **Wrap, never monkeypatch the module.** Global patching breaks other
  libraries and is undebuggable. ``instrument(client)`` returns a proxy.
* **Never break the caller.** Any instrumentation error is swallowed; the
  underlying call always happens. An observability library that can take down
  production is worse than no observability library.
* **Streaming is measured properly**, including time-to-first-token, which is
  the latency number users actually perceive.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

from ..core import semconv
from ..core.model import SpanKind
from ..sdk.tracer import Tracer, get_tracer


def _messages_to_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return str(messages)
    parts = []
    for message in messages:
        if isinstance(message, dict):
            role = message.get("role", "user")
            content = message.get("content")
            if isinstance(content, list):
                content = " ".join(
                    str(item.get("text", "")) for item in content if isinstance(item, dict)
                )
            parts.append(f"{role}: {content}")
        else:
            parts.append(str(message))
    return "\n".join(parts)


class _Completions:
    def __init__(self, inner: Any, tracer: Tracer, system: str) -> None:
        self._inner = inner
        self._tracer = tracer
        self._system = system

    def create(self, *args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model", "unknown")
        streaming = bool(kwargs.get("stream"))
        attributes = {
            semconv.LLM_SYSTEM: self._system,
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

        span_cm = self._tracer.span(f"llm.{model}", SpanKind.LLM, attributes)
        span = span_cm.__enter__()
        try:
            span.set(semconv.LLM_PROMPT, _messages_to_text(kwargs.get("messages")))
        except Exception:
            pass

        began = time.time()
        try:
            response = self._inner.create(*args, **kwargs)
        except Exception as exc:
            span_cm.__exit__(type(exc), exc, exc.__traceback__)
            raise

        if streaming:
            return _StreamProxy(response, span, span_cm, began, self._tracer)

        try:
            self._record(span, response, began)
        except Exception:
            pass
        span_cm.__exit__(None, None, None)
        return response

    def _record(self, span: Any, response: Any, began: float) -> None:
        usage = getattr(response, "usage", None)
        if usage is not None:
            span.set(semconv.LLM_INPUT_TOKENS, getattr(usage, "prompt_tokens", 0) or 0)
            span.set(semconv.LLM_OUTPUT_TOKENS, getattr(usage, "completion_tokens", 0) or 0)
            details = getattr(usage, "prompt_tokens_details", None)
            if details is not None:
                cached = getattr(details, "cached_tokens", 0) or 0
                if cached:
                    span.set(semconv.LLM_CACHED_INPUT_TOKENS, cached)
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
                span.set(
                    "gen_ai.response.tool_calls",
                    [getattr(call.function, "name", "") for call in tool_calls],
                )
        self._tracer.price(span)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _StreamProxy:
    """Wraps a streaming response so the span closes when the stream does."""

    def __init__(self, stream: Any, span: Any, span_cm: Any, began: float, tracer: Tracer) -> None:
        self._stream = stream
        self._span = span
        self._span_cm = span_cm
        self._began = began
        self._tracer = tracer
        self._chunks: list[str] = []
        self._first_token_at: float | None = None

    def __iter__(self) -> Iterator[Any]:
        try:
            for chunk in self._stream:
                if self._first_token_at is None:
                    self._first_token_at = time.time()
                    self._span.set(
                        "tracemind.llm.ttft_ms",
                        round((self._first_token_at - self._began) * 1000.0, 2),
                    )
                try:
                    delta = chunk.choices[0].delta
                    if getattr(delta, "content", None):
                        self._chunks.append(delta.content)
                except Exception:
                    pass
                yield chunk
        except Exception as exc:
            self._span_cm.__exit__(type(exc), exc, exc.__traceback__)
            raise
        else:
            self._finish()

    def _finish(self) -> None:
        try:
            text = "".join(self._chunks)
            self._span.set(semconv.LLM_COMPLETION, text)
            if not self._span.get(semconv.LLM_OUTPUT_TOKENS):
                from ..analysis.cost import approx_tokens

                self._span.set(semconv.LLM_OUTPUT_TOKENS, approx_tokens(text))
            self._tracer.price(self._span)
        except Exception:
            pass
        self._span_cm.__exit__(None, None, None)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._stream, item)


class _Chat:
    def __init__(self, inner: Any, tracer: Tracer, system: str) -> None:
        self.completions = _Completions(inner.completions, tracer, system)
        self._inner = inner

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class InstrumentedClient:
    """Transparent proxy: everything except ``chat`` passes straight through."""

    def __init__(
        self, client: Any, tracer: Tracer | None = None, system: str = "openai"
    ) -> None:
        self._client = client
        self._tracer = tracer or get_tracer()
        try:
            self.chat = _Chat(client.chat, self._tracer, system)
        except AttributeError:
            self.chat = client.chat  # not an OpenAI-shaped client; stay out of the way

    def __getattr__(self, item: str) -> Any:
        return getattr(self._client, item)


def instrument(client: Any, tracer: Tracer | None = None, system: str = "openai") -> Any:
    """Return a traced proxy around an OpenAI-compatible client.

    >>> client = tracemind.integrations.openai.instrument(OpenAI())
    """
    return InstrumentedClient(client, tracer=tracer, system=system)
