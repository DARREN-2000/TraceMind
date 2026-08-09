"""LangChain / LangGraph callback handler.

Implemented against LangChain's callback protocol by duck typing rather than by
subclassing ``BaseCallbackHandler``. LangChain's base classes have moved
packages three times; duck typing means TraceMind does not break when they move
again, and it means importing this module never requires LangChain.
"""

from __future__ import annotations

from typing import Any

from ..core import semconv
from ..core.model import Span, SpanKind, Status
from ..sdk.tracer import Tracer, get_tracer


class TraceMindCallbackHandler:
    """Attach with ``config={"callbacks": [TraceMindCallbackHandler()]}``."""

    raise_error = False
    ignore_llm = False
    ignore_chain = False
    ignore_agent = False
    ignore_retriever = False
    ignore_chat_model = False

    def __init__(self, tracer: Tracer | None = None) -> None:
        self.tracer = tracer or get_tracer()
        self._spans: dict[str, Span] = {}
        self._trace_id: str | None = None

    # -- helpers ----------------------------------------------------------
    def _start(
        self,
        run_id: Any,
        parent_run_id: Any,
        name: str,
        kind: str,
        attributes: dict[str, Any] | None = None,
    ) -> Span:
        parent = self._spans.get(str(parent_run_id)) if parent_run_id else None
        trace_id = parent.trace_id if parent else (self._trace_id or None)
        span = self.tracer.start_span(
            name=name,
            kind=kind,
            attributes=attributes or {},
            parent=parent,
            trace_id=trace_id,
        )
        self._trace_id = span.trace_id
        self._spans[str(run_id)] = span
        return span

    def _finish(self, run_id: Any, error: BaseException | None = None) -> Span | None:
        span = self._spans.pop(str(run_id), None)
        if span is None:
            return None
        if error is not None:
            span.status = Status.ERROR
            span.status_message = f"{type(error).__name__}: {error}"[:1000]
            from ..sdk.tracer import classify_error

            span.set(semconv.ERROR_TYPE, type(error).__name__)
            span.set(semconv.ERROR_CLASS, classify_error(error))
        self.tracer.end_span(span)
        if not self._spans:
            self._trace_id = None
        return span

    # -- chains / agents ---------------------------------------------------
    def on_chain_start(
        self,
        serialized: dict,
        inputs: Any,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or "chain"
        kind = SpanKind.AGENT if "agent" in str(name).lower() else SpanKind.CHAIN
        self._start(run_id, parent_run_id, str(name), kind, {"tracemind.input": _short(inputs)})

    def on_chain_end(self, outputs: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        span = self._spans.get(str(run_id))
        if span is not None:
            span.set("tracemind.output", _short(outputs))
        self._finish(run_id)

    def on_chain_error(self, error: BaseException, *, run_id: Any = None, **kwargs: Any) -> None:
        self._finish(run_id, error)

    # -- LLMs --------------------------------------------------------------
    def on_llm_start(
        self,
        serialized: dict,
        prompts: list,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        invocation_params: dict | None = None,
        **kwargs: Any,
    ) -> None:
        params = invocation_params or kwargs.get("invocation_params") or {}
        model = params.get("model") or params.get("model_name") or "unknown"
        attributes = {
            semconv.LLM_SYSTEM: params.get("_type", "langchain"),
            semconv.LLM_MODEL: model,
            semconv.LLM_PROMPT: "\n---\n".join(str(prompt) for prompt in prompts)[:8000],
        }
        if params.get("temperature") is not None:
            attributes[semconv.LLM_TEMPERATURE] = params["temperature"]
        self._start(run_id, parent_run_id, f"llm.{model}", SpanKind.LLM, attributes)

    on_chat_model_start = on_llm_start

    def on_llm_end(self, response: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        span = self._spans.get(str(run_id))
        if span is not None:
            usage = {}
            output = getattr(response, "llm_output", None) or {}
            usage = output.get("token_usage") or output.get("usage") or {}
            span.set(semconv.LLM_INPUT_TOKENS, usage.get("prompt_tokens", 0) or 0)
            span.set(semconv.LLM_OUTPUT_TOKENS, usage.get("completion_tokens", 0) or 0)
            span.set(semconv.LLM_RESPONSE_MODEL, output.get("model_name"))
            try:
                generations = response.generations[0][0]
                span.set(semconv.LLM_COMPLETION, str(getattr(generations, "text", ""))[:8000])
            except Exception:
                pass
            self.tracer.price(span)
        self._finish(run_id)

    def on_llm_error(self, error: BaseException, *, run_id: Any = None, **kwargs: Any) -> None:
        self._finish(run_id, error)

    # -- tools --------------------------------------------------------------
    def on_tool_start(
        self,
        serialized: dict,
        input_str: str,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        name = (serialized or {}).get("name", "tool")
        self._start(
            run_id,
            parent_run_id,
            f"tool.{name}",
            SpanKind.TOOL,
            {semconv.TOOL_NAME: name, semconv.TOOL_INPUT: _short(input_str)},
        )

    def on_tool_end(self, output: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        span = self._spans.get(str(run_id))
        if span is not None:
            span.set(semconv.TOOL_OUTPUT, _short(output))
        self._finish(run_id)

    def on_tool_error(self, error: BaseException, *, run_id: Any = None, **kwargs: Any) -> None:
        self._finish(run_id, error)

    # -- retrievers ----------------------------------------------------------
    def on_retriever_start(
        self,
        serialized: dict,
        query: str,
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        self._start(
            run_id,
            parent_run_id,
            "retriever",
            SpanKind.RETRIEVER,
            {semconv.RETRIEVAL_QUERY: _short(query)},
        )

    def on_retriever_end(self, documents: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        span = self._spans.get(str(run_id))
        if span is not None:
            try:
                span.set(semconv.RETRIEVAL_DOC_COUNT, len(documents))
                scores = [
                    doc.metadata.get("score")
                    for doc in documents
                    if getattr(doc, "metadata", None) and doc.metadata.get("score") is not None
                ]
                if scores:
                    span.set(semconv.RETRIEVAL_MAX_SCORE, max(scores))
                    span.set(semconv.RETRIEVAL_MEAN_SCORE, sum(scores) / len(scores))
            except Exception:
                pass
        self._finish(run_id)

    def on_retriever_error(
        self, error: BaseException, *, run_id: Any = None, **kwargs: Any
    ) -> None:
        self._finish(run_id, error)

    # LangChain calls these; they are irrelevant to span structure.
    def on_text(self, *args: Any, **kwargs: Any) -> None:
        return None

    def on_llm_new_token(self, *args: Any, **kwargs: Any) -> None:
        return None

    def on_agent_action(self, *args: Any, **kwargs: Any) -> None:
        return None

    def on_agent_finish(self, *args: Any, **kwargs: Any) -> None:
        return None


def _short(value: Any, limit: int = 4000) -> str:
    text = value if isinstance(value, str) else str(value)
    return text[:limit]


def callback_handler(tracer: Tracer | None = None) -> TraceMindCallbackHandler:
    return TraceMindCallbackHandler(tracer)
