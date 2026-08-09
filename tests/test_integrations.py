"""Provider integration tests.

The SDKs are not installed here, and that is the point: the adapters are duck
typed, so fake clients with the real response shapes exercise the same code
path a real client would. Two properties matter more than feature coverage:

1. The adapter must never break the caller. An observability library that can
   take down production is worse than no observability library.
2. The adapter must never silently record nothing. A swallowed exception that
   drops the completion, the token counts and the price is indistinguishable
   from "the model was never called", which is the worst possible telemetry.
"""

from __future__ import annotations

import types
import unittest

from tracemind.core import semconv
from tracemind.core.model import Status
from tracemind.integrations import anthropic as tm_anthropic
from tracemind.integrations import litellm as tm_litellm
from tracemind.integrations import openai as tm_openai
from tracemind.sdk.exporters import MemoryExporter
from tracemind.sdk.processor import SimpleSpanProcessor
from tracemind.sdk.tracer import Tracer

NS = types.SimpleNamespace


def tracer_with_memory():
    exporter = MemoryExporter()
    return Tracer(service="test", processor=SimpleSpanProcessor(exporter)), exporter


# -- OpenAI shaped fakes -------------------------------------------------


def openai_response(*, cached: int = 0, content: str = "hello there"):
    usage = NS(prompt_tokens=1000, completion_tokens=50, total_tokens=1050)
    if cached:
        usage.prompt_tokens_details = NS(cached_tokens=cached)
    return NS(
        model="gpt-4o-2024-08-06",
        usage=usage,
        choices=[NS(finish_reason="stop", message=NS(content=content, tool_calls=None))],
    )


class FakeOpenAI:
    def __init__(self, response=None, error=None):
        self._response = response
        self._error = error
        self.calls = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return self._response


class TestOpenAIAdapter(unittest.TestCase):
    def setUp(self):
        self.tracer, self.exporter = tracer_with_memory()

    def span(self):
        self.tracer.flush()
        return self.exporter.spans[0]

    def test_a_normal_call_records_tokens_completion_and_cost(self):
        client = tm_openai.instrument(FakeOpenAI(openai_response()), tracer=self.tracer)
        client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
        span = self.span()
        self.assertEqual(span.get(semconv.LLM_INPUT_TOKENS), 1000)
        self.assertEqual(span.get(semconv.LLM_OUTPUT_TOKENS), 50)
        self.assertEqual(span.get(semconv.LLM_COMPLETION), "hello there")
        self.assertEqual(span.get(semconv.LLM_RESPONSE_MODEL), "gpt-4o-2024-08-06")
        self.assertGreater(span.get(semconv.COST_USD) or 0, 0)

    def test_cached_tokens_are_recorded_and_do_not_abort_recording(self):
        """Regression: this used to reference a constant that did not exist.

        The resulting AttributeError was swallowed by the adapter's catch-all,
        so every request that hit the prompt cache silently lost its response
        model, finish reason, completion, tool calls and price. The assertions
        after the cached-token check are the real test.
        """
        client = tm_openai.instrument(FakeOpenAI(openai_response(cached=800)), tracer=self.tracer)
        client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
        span = self.span()
        self.assertEqual(span.get(semconv.LLM_CACHED_INPUT_TOKENS), 800)
        self.assertEqual(span.get(semconv.LLM_COMPLETION), "hello there")
        self.assertEqual(span.get(semconv.LLM_FINISH_REASON), "stop")
        self.assertIsNotNone(span.get(semconv.COST_USD))

    def test_provider_errors_propagate_and_mark_the_span_failed(self):
        client = tm_openai.instrument(
            FakeOpenAI(error=RuntimeError("rate limit exceeded")), tracer=self.tracer
        )
        with self.assertRaises(RuntimeError):
            client.chat.completions.create(model="gpt-4o", messages=[])
        span = self.span()
        self.assertEqual(span.status, Status.ERROR)
        self.assertIn("rate limit", span.status_message or "")

    def test_request_parameters_are_captured(self):
        client = tm_openai.instrument(FakeOpenAI(openai_response()), tracer=self.tracer)
        client.chat.completions.create(model="gpt-4o", messages=[], temperature=0.2, max_tokens=256)
        span = self.span()
        self.assertEqual(span.get(semconv.LLM_TEMPERATURE), 0.2)
        self.assertEqual(span.get(semconv.LLM_MAX_TOKENS), 256)

    def test_unrelated_attributes_pass_through_the_proxy(self):
        raw = FakeOpenAI(openai_response())
        raw.api_key = "sk-test"
        self.assertEqual(tm_openai.instrument(raw, tracer=self.tracer).api_key, "sk-test")


# -- Anthropic shaped fakes ----------------------------------------------


class FakeAnthropic:
    def __init__(self, response=None, error=None):
        self._response = response
        self._error = error
        self.messages = NS(create=self._create, stream=lambda **kw: "raw-stream")

    def _create(self, **kwargs):
        if self._error:
            raise self._error
        return self._response


def anthropic_response(*, cache_read: int = 0, cache_write: int = 0):
    usage = NS(
        input_tokens=1200,
        output_tokens=64,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_write,
    )
    return NS(
        model="claude-3-5-sonnet-20241022",
        usage=usage,
        stop_reason="end_turn",
        content=[
            NS(type="text", text="the answer is 42"),
            NS(type="tool_use", name="search_docs"),
        ],
    )


class TestAnthropicAdapter(unittest.TestCase):
    def setUp(self):
        self.tracer, self.exporter = tracer_with_memory()

    def span(self):
        self.tracer.flush()
        return self.exporter.spans[0]

    def test_messages_create_records_the_anthropic_usage_shape(self):
        client = tm_anthropic.instrument(FakeAnthropic(anthropic_response()), tracer=self.tracer)
        client.messages.create(
            model="claude-3-5-sonnet",
            max_tokens=1024,
            messages=[{"role": "user", "content": "what is the answer"}],
        )
        span = self.span()
        self.assertEqual(span.get(semconv.LLM_INPUT_TOKENS), 1200)
        self.assertEqual(span.get(semconv.LLM_OUTPUT_TOKENS), 64)
        self.assertEqual(span.get(semconv.LLM_FINISH_REASON), "end_turn")
        self.assertEqual(span.get(semconv.LLM_SYSTEM), "anthropic")

    def test_only_text_blocks_become_the_completion(self):
        client = tm_anthropic.instrument(FakeAnthropic(anthropic_response()), tracer=self.tracer)
        client.messages.create(model="claude-3-5-sonnet", messages=[])
        span = self.span()
        self.assertEqual(span.get(semconv.LLM_COMPLETION), "the answer is 42")
        self.assertEqual(span.get("gen_ai.response.tool_calls"), ["search_docs"])

    def test_cache_reads_and_writes_are_recorded_separately(self):
        """They bill at different rates, so collapsing them misprices the call."""
        client = tm_anthropic.instrument(
            FakeAnthropic(anthropic_response(cache_read=900, cache_write=300)),
            tracer=self.tracer,
        )
        client.messages.create(model="claude-3-5-sonnet", messages=[])
        span = self.span()
        self.assertEqual(span.get(semconv.LLM_CACHED_INPUT_TOKENS), 900)
        self.assertEqual(span.get("gen_ai.usage.cache_creation_input_tokens"), 300)

    def test_the_system_prompt_is_captured(self):
        client = tm_anthropic.instrument(FakeAnthropic(anthropic_response()), tracer=self.tracer)
        client.messages.create(
            model="claude-3-5-sonnet",
            system="you are terse",
            messages=[{"role": "user", "content": "hi"}],
        )
        span = self.span()
        self.assertEqual(span.get(semconv.LLM_SYSTEM_PROMPT), "you are terse")
        self.assertIn("system: you are terse", span.get(semconv.LLM_PROMPT))

    def test_streaming_measures_time_to_first_token(self):
        events = [
            NS(
                type="message_start",
                message=NS(
                    model="claude-3-5-sonnet",
                    usage=NS(input_tokens=500, cache_read_input_tokens=0),
                ),
            ),
            NS(type="content_block_delta", delta=NS(text="the ")),
            NS(type="content_block_delta", delta=NS(text="answer")),
            NS(
                type="message_delta",
                delta=NS(stop_reason="end_turn"),
                usage=NS(output_tokens=2),
            ),
        ]
        client = tm_anthropic.instrument(FakeAnthropic(iter(events)), tracer=self.tracer)
        stream = client.messages.create(model="claude-3-5-sonnet", messages=[], stream=True)
        self.assertEqual(len(list(stream)), 4)
        span = self.span()
        self.assertIsNotNone(span.get("tracemind.llm.ttft_ms"))
        self.assertEqual(span.get(semconv.LLM_COMPLETION), "the answer")
        self.assertEqual(span.get(semconv.LLM_OUTPUT_TOKENS), 2)
        self.assertEqual(span.get(semconv.LLM_INPUT_TOKENS), 500)

    def test_errors_propagate_and_mark_the_span_failed(self):
        client = tm_anthropic.instrument(
            FakeAnthropic(error=RuntimeError("overloaded")), tracer=self.tracer
        )
        with self.assertRaises(RuntimeError):
            client.messages.create(model="claude-3-5-sonnet", messages=[])
        self.assertEqual(self.span().status, Status.ERROR)

    def test_a_malformed_response_does_not_break_the_caller(self):
        """Recording is best effort; returning the response is not."""
        client = tm_anthropic.instrument(FakeAnthropic(NS()), tracer=self.tracer)
        self.assertIsNotNone(client.messages.create(model="m", messages=[]))


# -- LiteLLM --------------------------------------------------------------


class TestLiteLlmAdapter(unittest.TestCase):
    def setUp(self):
        self.tracer, self.exporter = tracer_with_memory()

    def span(self):
        self.tracer.flush()
        return self.exporter.spans[0]

    def test_wrapping_records_an_openai_shaped_response(self):
        traced = tm_litellm.wrap(lambda **kw: openai_response(), tracer=self.tracer)
        traced(model="anthropic/claude-3-5-sonnet", messages=[])
        span = self.span()
        self.assertEqual(span.get(semconv.LLM_INPUT_TOKENS), 1000)
        self.assertEqual(span.get(semconv.LLM_COMPLETION), "hello there")

    def test_the_provider_is_derived_from_the_model_prefix(self):
        traced = tm_litellm.wrap(lambda **kw: openai_response(), tracer=self.tracer)
        traced(model="anthropic/claude-3-5-sonnet", messages=[])
        self.assertEqual(self.span().get(semconv.LLM_SYSTEM), "anthropic")

    def test_a_reported_cost_beats_an_estimated_one(self):
        """LiteLLM knows prices for models TraceMind has never heard of."""
        response = openai_response()
        response._hidden_params = {"response_cost": 0.01234}
        traced = tm_litellm.wrap(lambda **kw: response, tracer=self.tracer)
        traced(model="cohere/command-r", messages=[])
        span = self.span()
        self.assertAlmostEqual(span.get(semconv.COST_USD), 0.01234)
        self.assertEqual(span.get(semconv.COST_SOURCE), "litellm")

    def test_without_a_reported_cost_the_local_price_table_is_used(self):
        traced = tm_litellm.wrap(lambda **kw: openai_response(), tracer=self.tracer)
        traced(model="gpt-4o", messages=[])
        self.assertNotEqual(self.span().get(semconv.COST_SOURCE), "litellm")

    def test_instrument_is_idempotent_so_calls_are_not_double_counted(self):
        module = NS(completion=lambda **kw: openai_response())
        tm_litellm.instrument(module, tracer=self.tracer)
        first = module.completion
        tm_litellm.instrument(module, tracer=self.tracer)
        self.assertIs(module.completion, first)

    def test_uninstrument_restores_the_original(self):
        def original(**kwargs):
            return openai_response()

        module = NS(completion=original)
        tm_litellm.instrument(module, tracer=self.tracer)
        self.assertIsNot(module.completion, original)
        tm_litellm.uninstrument(module)
        self.assertIs(module.completion, original)

    def test_errors_propagate(self):
        def boom(**kwargs):
            raise RuntimeError("budget exceeded")

        traced = tm_litellm.wrap(boom, tracer=self.tracer)
        with self.assertRaises(RuntimeError):
            traced(model="gpt-4o", messages=[])
        self.assertEqual(self.span().status, Status.ERROR)


class TestAdapterSelection(unittest.TestCase):
    def test_an_anthropic_shaped_client_selects_the_anthropic_adapter(self):
        from tracemind import integrations

        wrapped = integrations.instrument(FakeAnthropic(anthropic_response()))
        self.assertIsInstance(wrapped, tm_anthropic.InstrumentedAnthropic)

    def test_an_openai_shaped_client_selects_the_openai_adapter(self):
        from tracemind import integrations

        wrapped = integrations.instrument(FakeOpenAI(openai_response()))
        self.assertIsInstance(wrapped, tm_openai.InstrumentedClient)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
