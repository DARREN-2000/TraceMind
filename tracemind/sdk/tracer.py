"""The tracing SDK.

Goals, in priority order:

1. **Never break the caller.** Every public entry point is exception-safe. If
   TraceMind itself has a bug, the user's request still succeeds.
2. **Zero-config to first trace.** ``from tracemind import observe`` and one
   decorator must be enough.
3. **Async, threads and generators all work.** Context lives in a
   ``ContextVar``, so it propagates into tasks and is isolated per task.
4. **No dependencies.** stdlib only.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import json
import os
import traceback
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

from ..analysis import cost as cost_mod
from ..core import ids, semconv
from ..core.model import Span, SpanKind, Status
from ..core.redact import RedactionPolicy
from ..core.redact import apply as redact_apply
from .exporters import ConsoleExporter, Exporter, exporter_from_env
from .processor import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanProcessor,
    TailSamplingPolicy,
    TailSamplingProcessor,
)

F = TypeVar("F", bound=Callable[..., Any])

_current_span: contextvars.ContextVar[Span | None] = contextvars.ContextVar(
    "tracemind_current_span", default=None
)
_current_root: contextvars.ContextVar[Span | None] = contextvars.ContextVar(
    "tracemind_current_root", default=None
)


def _truncate_repr(value: Any, limit: int = 2000) -> Any:
    """JSON-safe, size-bounded representation of arbitrary user objects."""
    try:
        json.dumps(value)
        text = value if isinstance(value, str) else json.dumps(value)
    except Exception:
        text = repr(value)
    if isinstance(text, str) and len(text) > limit:
        return text[:limit] + f"...[+{len(text) - limit} chars]"
    return value if isinstance(value, (int, float, bool)) or value is None else text


class Tracer:
    """Creates spans and hands finished ones to a processor."""

    def __init__(
        self,
        service: str = "unknown-service",
        environment: str = "dev",
        release: str = "unknown",
        processor: SpanProcessor | None = None,
        exporter: Exporter | None = None,
        redaction: RedactionPolicy | None = None,
        enabled: bool = True,
        capture_payloads: bool = True,
    ) -> None:
        self.service = service
        self.environment = environment
        self.release = release
        self.enabled = enabled
        self.capture_payloads = capture_payloads
        self.redaction = redaction or RedactionPolicy()
        if processor is None:
            processor = SimpleSpanProcessor(exporter or ConsoleExporter())
        self.processor = processor

    # -- context ---------------------------------------------------------
    @staticmethod
    def current_span() -> Span | None:
        return _current_span.get()

    @staticmethod
    def current_trace_id() -> str | None:
        span = _current_span.get()
        return span.trace_id if span else None

    def traceparent(self) -> str | None:
        """Header value to propagate the active context to another service."""
        span = _current_span.get()
        if not span:
            return None
        return ids.format_traceparent(span.trace_id, span.span_id)

    # -- span lifecycle --------------------------------------------------
    def start_span(
        self,
        name: str,
        kind: str = SpanKind.CUSTOM,
        attributes: dict[str, Any] | None = None,
        parent: Span | None = None,
        traceparent: str | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> Span:
        parent = parent if parent is not None else _current_span.get()
        trace_id = parent.trace_id if parent else None
        parent_span_id = parent.span_id if parent else None

        if parent is None and traceparent:
            parsed = ids.parse_traceparent(traceparent)
            if parsed:
                trace_id, parent_span_id, _sampled = parsed

        root = _current_root.get()
        return Span(
            name=name,
            kind=kind if kind in SpanKind.ALL else SpanKind.CUSTOM,
            trace_id=trace_id or ids.new_trace_id(),
            parent_span_id=parent_span_id,
            attributes=dict(attributes or {}),
            service=self.service,
            environment=self.environment,
            release=self.release,
            session_id=session_id
            or (parent.session_id if parent else None)
            or (root.session_id if root else None),
            user_id=user_id
            or (parent.user_id if parent else None)
            or (root.user_id if root else None),
        )

    def end_span(self, span: Span, status: str | None = None) -> None:
        """Finalize a span: price it, redact it, ship it."""
        try:
            if span.end_time is None:
                import time

                span.end_time = time.time()
            if status:
                span.status = status
            elif span.status == Status.UNSET:
                span.status = Status.OK
            cost_mod.price_span(span)
            span.attributes = redact_apply(span.attributes, self.redaction)
            for event in span.events:
                event["attributes"] = redact_apply(event.get("attributes") or {}, self.redaction)
            if self.enabled:
                self.processor.on_end(span)
        except Exception:  # pragma: no cover - telemetry never breaks callers
            pass

    @contextlib.contextmanager
    def span(
        self,
        name: str,
        kind: str = SpanKind.CUSTOM,
        attributes: dict[str, Any] | None = None,
        traceparent: str | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
        record_exception: bool = True,
    ) -> Iterator[Span]:
        """Context manager producing an active span.

        Exceptions are recorded with their type on the span and re-raised: the
        span must reflect reality, and swallowing the error would be a lie.
        """
        span = self.start_span(
            name,
            kind,
            attributes,
            traceparent=traceparent,
            session_id=session_id,
            user_id=user_id,
        )
        span_token = _current_span.set(span)
        root_token = _current_root.set(_current_root.get() or span)
        try:
            yield span
            if span.status == Status.UNSET:
                span.status = Status.OK
        except BaseException as exc:
            if record_exception:
                span.status = Status.ERROR
                span.status_message = f"{type(exc).__name__}: {exc}"[:1000]
                span.set(semconv.ERROR_TYPE, type(exc).__name__)
                span.set(semconv.ERROR_CLASS, classify_error(exc))
                span.add_event(
                    "exception",
                    {
                        "exception.type": type(exc).__name__,
                        "exception.message": str(exc)[:1000],
                        "exception.stacktrace": "".join(
                            traceback.format_exception(type(exc), exc, exc.__traceback__)
                        )[-4000:],
                    },
                )
            raise
        finally:
            _current_span.reset(span_token)
            _current_root.reset(root_token)
            self.end_span(span)

    # -- convenience helpers --------------------------------------------
    def record_llm(
        self,
        name: str = "llm.call",
        *,
        model: str,
        provider: str | None = None,
        prompt: Any | None = None,
        completion: Any | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cached_input_tokens: int | None = None,
        temperature: float | None = None,
        finish_reason: str | None = None,
        prompt_id: str | None = None,
        prompt_version: str | None = None,
        duration_ms: float | None = None,
        error: BaseException | None = None,
        **extra: Any,
    ) -> Span:
        """Record an already-completed LLM call as a single span.

        Useful when instrumenting a client you do not control, or when
        backfilling traces from provider logs.
        """
        attributes: dict[str, Any] = {semconv.LLM_MODEL: model}
        if provider:
            attributes[semconv.LLM_PROVIDER] = provider
        if temperature is not None:
            attributes[semconv.LLM_TEMPERATURE] = temperature
        if finish_reason:
            attributes[semconv.LLM_FINISH_REASON] = finish_reason
        if input_tokens is not None:
            attributes[semconv.LLM_INPUT_TOKENS] = int(input_tokens)
        if output_tokens is not None:
            attributes[semconv.LLM_OUTPUT_TOKENS] = int(output_tokens)
        if cached_input_tokens is not None:
            attributes[semconv.LLM_CACHED_INPUT_TOKENS] = int(cached_input_tokens)
        if prompt_id:
            attributes[semconv.PROMPT_ID] = prompt_id
        if prompt_version:
            attributes[semconv.PROMPT_VERSION] = str(prompt_version)
        if self.capture_payloads:
            if prompt is not None:
                attributes[semconv.LLM_PROMPT] = _truncate_repr(prompt)
            if completion is not None:
                attributes[semconv.LLM_COMPLETION] = _truncate_repr(completion)
        attributes.update(extra)

        span = self.start_span(name, SpanKind.LLM, attributes)
        if duration_ms is not None:
            span.end_time = span.start_time + duration_ms / 1000.0
        if error is not None:
            span.status = Status.ERROR
            span.status_message = f"{type(error).__name__}: {error}"[:1000]
            span.set(semconv.ERROR_TYPE, type(error).__name__)
            span.set(semconv.ERROR_CLASS, classify_error(error))
        self.end_span(span)
        return span

    def score(
        self,
        scorer: str,
        value: float,
        *,
        trace_id: str | None = None,
        passed: bool | None = None,
        explanation: str | None = None,
    ) -> None:
        """Attach an online score (user feedback, guardrail, judge) to a trace."""
        span = self.start_span(f"score.{scorer}", SpanKind.EVAL)
        if trace_id:
            span.trace_id = trace_id
            span.parent_span_id = None
        span.set("tracemind.score.name", scorer)
        span.set("tracemind.score.value", float(value))
        span.set("tracemind.score.passed", bool(value >= 0.5 if passed is None else passed))
        if explanation:
            span.set("tracemind.score.explanation", explanation)
        self.end_span(span)

    def price(self, span: Span) -> float | None:
        """Attach a cost estimate to a span and return it (idempotent)."""
        return cost_mod.price_span(span)

    def flush(self, timeout: float = 5.0) -> bool:
        return self.processor.flush(timeout)

    def shutdown(self, timeout: float = 5.0) -> None:
        self.processor.shutdown(timeout)


def classify_error(exc: BaseException) -> str:
    """Bucket an exception into an operator-meaningful class.

    The root-cause engine groups by this instead of the raw exception type,
    because ``APITimeoutError`` from three SDKs is one incident, not three.
    """
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    blob = f"{name} {message}"
    table = (
        ("rate_limit", ("ratelimit", "rate limit", "429", "quota", "too many requests")),
        ("timeout", ("timeout", "timedout", "timed out", "deadline", "read timed")),
        (
            "context_length",
            ("context length", "maximum context", "too many tokens", "context_length"),
        ),
        ("content_filter", ("content filter", "content_policy", "safety", "moderation", "refusal")),
        ("auth", ("unauthorized", "authentication", "forbidden", "401", "403", "api key")),
        (
            "parse",
            (
                "json",
                "parse",
                "decode",
                "validation",
                "schema",
                "pydantic",
                "expecting value",
                "unterminated string",
            ),
        ),
        ("tool", ("tool", "function call", "unknown tool")),
        ("network", ("connection", "dns", "socket", "ssl", "unreachable")),
        ("upstream_5xx", ("500", "502", "503", "504", "internal server error", "overloaded")),
        ("not_found", ("notfound", "not found", "404")),
    )
    for label, needles in table:
        if any(needle in blob for needle in needles):
            return label
    return "unknown"


# --------------------------------------------------------------------------
# Global tracer
# --------------------------------------------------------------------------
_tracer: Tracer | None = None


def configure(
    service: str | None = None,
    environment: str | None = None,
    release: str | None = None,
    *,
    exporter: Exporter | str | None = None,
    db: str | None = None,
    endpoint: str | None = None,
    batch: bool = True,
    tail_sampling: TailSamplingPolicy | None = None,
    redaction: RedactionPolicy | None = None,
    capture_payloads: bool | None = None,
    enabled: bool | None = None,
) -> Tracer:
    """Install the global tracer. Environment variables fill the gaps.

    Recognized env vars: ``TRACEMIND_SERVICE``, ``TRACEMIND_ENV``,
    ``TRACEMIND_RELEASE``, ``TRACEMIND_DB``, ``TRACEMIND_ENDPOINT``,
    ``TRACEMIND_EXPORTER``, ``TRACEMIND_DISABLED``, ``TRACEMIND_CAPTURE_PAYLOADS``.
    """
    global _tracer

    if isinstance(exporter, str):
        # Accept the same names the env var uses, so a config file or a CLI flag
        # can select an exporter without importing anything.
        kind = exporter.strip().lower()
        if kind == "sqlite":
            from .exporters import SqliteExporter

            exporter = SqliteExporter(db or os.getenv("TRACEMIND_DB", "tracemind.db"))
        elif kind == "http":
            from .exporters import HttpExporter

            exporter = HttpExporter(
                endpoint or os.getenv("TRACEMIND_ENDPOINT", "http://localhost:4318/v1/traces")
            )
        else:
            previous = os.environ.get("TRACEMIND_EXPORTER")
            os.environ["TRACEMIND_EXPORTER"] = kind
            try:
                exporter = exporter_from_env()
            finally:
                if previous is None:
                    os.environ.pop("TRACEMIND_EXPORTER", None)
                else:
                    os.environ["TRACEMIND_EXPORTER"] = previous

    if exporter is None:
        if db:
            from .exporters import SqliteExporter

            exporter = SqliteExporter(db)
        elif endpoint:
            from .exporters import HttpExporter

            exporter = HttpExporter(endpoint)
        else:
            exporter = exporter_from_env()

    processor: SpanProcessor = (
        BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter)
    )
    if tail_sampling is not None:
        processor = TailSamplingProcessor(processor, tail_sampling)

    env_payloads = os.getenv("TRACEMIND_CAPTURE_PAYLOADS")
    if capture_payloads is None and env_payloads is not None:
        capture_payloads = env_payloads not in ("0", "false", "False")
    if capture_payloads is None:
        capture_payloads = True
    if redaction is None:
        redaction = RedactionPolicy() if capture_payloads else RedactionPolicy.strict()

    if enabled is None:
        enabled = os.getenv("TRACEMIND_DISABLED") not in ("1", "true", "True")

    if _tracer is not None:
        _tracer.shutdown(timeout=1.0)

    _tracer = Tracer(
        service=service or os.getenv("TRACEMIND_SERVICE", "unknown-service"),
        environment=environment or os.getenv("TRACEMIND_ENV", "dev"),
        release=release or os.getenv("TRACEMIND_RELEASE", "unknown"),
        processor=processor,
        redaction=redaction,
        enabled=enabled,
        capture_payloads=capture_payloads,
    )
    return _tracer


def get_tracer() -> Tracer:
    """Return the global tracer, configuring a default one on first use."""
    global _tracer
    if _tracer is None:
        _tracer = configure()
    return _tracer


def set_tracer(tracer: Tracer) -> None:
    global _tracer
    _tracer = tracer


def span(name: str, kind: str = SpanKind.CUSTOM, **kwargs: Any):
    """Module-level shorthand for ``get_tracer().span(...)``."""
    return get_tracer().span(name, kind, **kwargs)


def current_trace_id() -> str | None:
    return Tracer.current_trace_id()


def current_span() -> Span | None:
    return Tracer.current_span()


def flush(timeout: float = 5.0) -> bool:
    return get_tracer().flush(timeout)


def shutdown(timeout: float = 5.0) -> None:
    global _tracer
    if _tracer is not None:
        _tracer.shutdown(timeout)
        _tracer = None


def observe(
    _fn: F | None = None,
    *,
    name: str | None = None,
    kind: str = SpanKind.CUSTOM,
    capture_input: bool = False,
    capture_output: bool = False,
    attributes: dict[str, Any] | None = None,
) -> Any:
    """Decorator that traces a function, sync or async, generator or not.

    Input/output capture is opt-in. Defaulting it on is how observability
    vendors accidentally exfiltrate customer PII, so the safe choice is the
    default choice.

    Example:
        >>> @observe(kind="tool", capture_output=True)
        ... def search(query: str) -> list[str]:
        ...     return ["result"]
    """

    def decorate(fn: F) -> F:
        span_name = name or getattr(fn, "__qualname__", getattr(fn, "__name__", "fn"))

        def build_attributes(args: tuple, kwargs: dict) -> dict[str, Any]:
            attrs = dict(attributes or {})
            if kind == SpanKind.TOOL:
                attrs.setdefault(semconv.TOOL_NAME, span_name)
            if capture_input:
                try:
                    bound = inspect.signature(fn).bind_partial(*args, **kwargs)
                    payload = {
                        key: _truncate_repr(value)
                        for key, value in bound.arguments.items()
                        if key not in ("self", "cls")
                    }
                    key = semconv.TOOL_INPUT if kind == SpanKind.TOOL else "tracemind.input"
                    attrs[key] = payload
                except Exception:
                    pass
            return attrs

        def record_output(active: Span, result: Any) -> None:
            if not capture_output:
                return
            key = semconv.TOOL_OUTPUT if kind == SpanKind.TOOL else "tracemind.output"
            active.set(key, _truncate_repr(result))

        if inspect.isasyncgenfunction(fn):

            @functools.wraps(fn)
            async def async_gen_wrapper(*args: Any, **kwargs: Any):
                tracer = get_tracer()
                with tracer.span(span_name, kind, build_attributes(args, kwargs)) as active:
                    count = 0
                    async for item in fn(*args, **kwargs):
                        count += 1
                        yield item
                    active.set("tracemind.stream.items", count)

            return async_gen_wrapper  # type: ignore[return-value]

        if inspect.isgeneratorfunction(fn):

            @functools.wraps(fn)
            def gen_wrapper(*args: Any, **kwargs: Any):
                tracer = get_tracer()
                with tracer.span(span_name, kind, build_attributes(args, kwargs)) as active:
                    count = 0
                    for item in fn(*args, **kwargs):
                        count += 1
                        yield item
                    active.set("tracemind.stream.items", count)

            return gen_wrapper  # type: ignore[return-value]

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any):
                tracer = get_tracer()
                with tracer.span(span_name, kind, build_attributes(args, kwargs)) as active:
                    result = await fn(*args, **kwargs)
                    record_output(active, result)
                    return result

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any):
            tracer = get_tracer()
            with tracer.span(span_name, kind, build_attributes(args, kwargs)) as active:
                result = fn(*args, **kwargs)
                record_output(active, result)
                return result

        return sync_wrapper  # type: ignore[return-value]

    if _fn is not None:
        return decorate(_fn)
    return decorate


def record_llm(name: str = "llm.call", **kwargs: Any) -> Span:
    """Module-level shorthand for ``get_tracer().record_llm(...)``."""
    return get_tracer().record_llm(name, **kwargs)


def score(scorer: str, value: float, **kwargs: Any) -> None:
    """Module-level shorthand for ``get_tracer().score(...)``."""
    get_tracer().score(scorer, value, **kwargs)
