"""Anthropic Messages API instrumentation.

Same contract as the OpenAI integration: wrap the client, never monkeypatch
the module, and never break the caller. The differences that matter are in the
response shape rather than the philosophy:

* usage is ``input_tokens`` / ``output_tokens`` rather than prompt/completion,
* prompt caching is reported as ``cache_creation_input_tokens`` and
  ``cache_read_input_tokens``, and those are billed at different rates, so both
  are recorded rather than collapsed into one number,
* the system prompt is a top-level argument, not a message,
* content is a list of typed blocks, so text and tool use have to be separated,
* streaming is an event stream (``content_block_delta``), not chat chunks.

Usage::

    import anthropic, tracemind.integrations.anthropic as tm_anthropic
    client = tm_anthropic.instrument(anthropic.Anthropic())
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

from ..core import semconv
from ..core.model import SpanKind
from ..sdk.tracer import Tracer, get_tracer


def _messages_to_text(messages: Any, system: Any = None) -> str:
    parts = []
    if system:
        if isinstance(system, list):
            system = " ".join(
                str(block.get("text", "")) for block in system if isinstance(block, dict)
            )
        parts.append(f"system: {system}")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict):
                role = message.get("role", "user")
                content = message.get("content")
                if isinstance(content, list):
                    content = " ".join(
                        str(block.get("text", ""))
                        for block in content
                        if isinstance(block, dict) and block.get("type") in (None, "text")
                    )
                parts.append(f"{role}: {content}")
            else:
                parts.append(str(message))
    else:
        parts.append(str(messages))
    return "\n".join(parts)


def _text_from_content(content: Any) -> str:
    """Concatenate the text blocks of a Messages response."""
    if not isinstance(content, (list, tuple)):
        return str(content or "")
    chunks = []
    for block in content:
        if getattr(block, "type", None) == "text" or isinstance(block, str):
            chunks.append(getattr(block, "text", None) or str(block))
        elif isinstance(block, dict) and block.get("type") == "text":
            chunks.append(str(block.get("text", "")))
    return "".join(chunks)


def _tool_names(content: Any) -> list:
    names = []
    if isinstance(content, (list, tuple)):
        for block in content:
            if getattr(block, "type", None) == "tool_use":
                names.append(getattr(block, "name", "") or "")
            elif isinstance(block, dict) and block.get("type") == "tool_use":
                names.append(str(block.get("name", "")))
    return [name for name in names if name]


class _Messages:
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
            span.set(
                semconv.LLM_PROMPT,
                _messages_to_text(kwargs.get("messages"), kwargs.get("system")),
            )
            if kwargs.get("system"):
                span.set(semconv.LLM_SYSTEM_PROMPT, str(kwargs["system"])[:2000])
        except Exception:
            pass

        began = time.time()
        try:
            response = self._inner.create(*args, **kwargs)
        except Exception as exc:
            span_cm.__exit__(type(exc), exc, exc.__traceback__)
            raise

        if streaming:
            return _EventStreamProxy(response, span, span_cm, began, self._tracer)

        try:
            self._record(span, response, began)
        except Exception:
            pass
        span_cm.__exit__(None, None, None)
        return response

    def stream(self, *args: Any, **kwargs: Any) -> Any:
        """Pass through ``messages.stream(...)``.

        The SDK's streaming helper is a context manager with its own lifecycle;
        wrapping it correctly means owning its accumulation semantics. Rather
        than half-instrument it and report wrong token counts, this returns the
        real object untouched. Use ``create(stream=True)`` for traced streaming.
        """
        return self._inner.stream(*args, **kwargs)

    def _record(self, span: Any, response: Any, began: float) -> None:
        usage = getattr(response, "usage", None)
        if usage is not None:
            span.set(semconv.LLM_INPUT_TOKENS, getattr(usage, "input_tokens", 0) or 0)
            span.set(semconv.LLM_OUTPUT_TOKENS, getattr(usage, "output_tokens", 0) or 0)
            # Cache writes and cache reads bill differently; recording only one
            # of them would silently misprice every cached conversation.
            cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
            cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
            if cache_read:
                span.set(semconv.LLM_CACHED_INPUT_TOKENS, cache_read)
            if cache_write:
                span.set("gen_ai.usage.cache_creation_input_tokens", cache_write)
        span.set(semconv.LLM_RESPONSE_MODEL, getattr(response, "model", None))
        span.set(semconv.LLM_FINISH_REASON, getattr(response, "stop_reason", None))

        content = getattr(response, "content", None)
        text = _text_from_content(content)
        if text:
            span.set(semconv.LLM_COMPLETION, text)
        tools = _tool_names(content)
        if tools:
            span.set("gen_ai.response.tool_calls", tools)
        self._tracer.price(span)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _EventStreamProxy:
    """Wraps a raw Anthropic event stream so the span closes when it does."""

    def __init__(self, stream: Any, span: Any, span_cm: Any, began: float, tracer: Tracer) -> None:
        self._stream = stream
        self._span = span
        self._span_cm = span_cm
        self._began = began
        self._tracer = tracer
        self._chunks: list = []
        self._first_token_at: float | None = None

    def __iter__(self) -> Iterator[Any]:
        try:
            for event in self._stream:
                self._observe(event)
                yield event
        except Exception as exc:
            self._span_cm.__exit__(type(exc), exc, exc.__traceback__)
            raise
        else:
            self._finish()

    def _observe(self, event: Any) -> None:
        try:
            kind = getattr(event, "type", None)
            if kind == "content_block_delta":
                if self._first_token_at is None:
                    self._first_token_at = time.time()
                    self._span.set(
                        "tracemind.llm.ttft_ms",
                        round((self._first_token_at - self._began) * 1000.0, 2),
                    )
                delta = getattr(event, "delta", None)
                text = getattr(delta, "text", None)
                if text:
                    self._chunks.append(text)
            elif kind == "message_start":
                message = getattr(event, "message", None)
                usage = getattr(message, "usage", None)
                if usage is not None:
                    self._span.set(semconv.LLM_INPUT_TOKENS, getattr(usage, "input_tokens", 0) or 0)
                    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
                    if cache_read:
                        self._span.set(semconv.LLM_CACHED_INPUT_TOKENS, cache_read)
                if message is not None:
                    self._span.set(semconv.LLM_RESPONSE_MODEL, getattr(message, "model", None))
            elif kind == "message_delta":
                usage = getattr(event, "usage", None)
                if usage is not None and getattr(usage, "output_tokens", None):
                    self._span.set(semconv.LLM_OUTPUT_TOKENS, usage.output_tokens)
                delta = getattr(event, "delta", None)
                if getattr(delta, "stop_reason", None):
                    self._span.set(semconv.LLM_FINISH_REASON, delta.stop_reason)
        except Exception:
            pass

    def _finish(self) -> None:
        try:
            text = "".join(self._chunks)
            if text:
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


class InstrumentedAnthropic:
    """Transparent proxy: everything except ``messages`` passes through."""

    def __init__(
        self, client: Any, tracer: Tracer | None = None, system: str = "anthropic"
    ) -> None:
        self._client = client
        self._tracer = tracer or get_tracer()
        try:
            self.messages = _Messages(client.messages, self._tracer, system)
        except AttributeError:
            # Not an Anthropic-shaped client; stay out of the way.
            self.messages = getattr(client, "messages", None)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._client, item)


def instrument(client: Any, tracer: Tracer | None = None, system: str = "anthropic") -> Any:
    """Return a traced proxy around an Anthropic client."""
    return InstrumentedAnthropic(client, tracer=tracer, system=system)
