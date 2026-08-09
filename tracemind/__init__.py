"""TraceMind — the root-cause engine for LLM and agent systems.

Quick start::

    import tracemind

    tracemind.configure(service="my-agent", exporter="sqlite", db="tracemind.db")

    @tracemind.observe(kind="agent")
    def answer(question: str) -> str:
        ...

Then ``tracemind serve`` for the dashboard, ``tracemind rootcause`` for ranked
explanations, and ``tracemind gate`` in CI.

The public surface is intentionally small. Everything else is reachable through
the submodules (``tracemind.analysis``, ``tracemind.evals``, ``tracemind.replay``,
``tracemind.store``), which are imported lazily so that importing the SDK in a
latency-sensitive application does not pull in the analysis stack.
"""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"

from .core.model import (
    EvalResult,
    RunMeta,
    Span,
    SpanKind,
    Status,
    TraceSummary,
    critical_path,
    span_tree,
)
from .core.redact import RedactionPolicy
from .sdk import (
    BatchSpanProcessor,
    ConsoleExporter,
    HttpExporter,
    JsonlFileExporter,
    MemoryExporter,
    MultiExporter,
    SimpleSpanProcessor,
    SqliteExporter,
    TailSamplingPolicy,
    TailSamplingProcessor,
    Tracer,
    configure,
    current_span,
    current_trace_id,
    flush,
    get_tracer,
    observe,
    record_llm,
    score,
    set_tracer,
    shutdown,
    span,
)

_LAZY = {
    "analysis": "tracemind.analysis",
    "evals": "tracemind.evals",
    "integrations": "tracemind.integrations",
    "replay": "tracemind.replay",
    "server": "tracemind.server",
    "store": "tracemind.store",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        module = importlib.import_module(_LAZY[name])
        globals()[name] = module
        return module
    if name == "TraceStore":
        from .store.store import TraceStore

        return TraceStore
    raise AttributeError(f"module 'tracemind' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals()) + list(_LAZY) + ["TraceStore"])


__all__ = [
    "BatchSpanProcessor",
    "ConsoleExporter",
    "EvalResult",
    "HttpExporter",
    "JsonlFileExporter",
    "MemoryExporter",
    "MultiExporter",
    "RedactionPolicy",
    "RunMeta",
    "SimpleSpanProcessor",
    "Span",
    "SpanKind",
    "SqliteExporter",
    "Status",
    "TailSamplingPolicy",
    "TailSamplingProcessor",
    "TraceStore",
    "TraceSummary",
    "Tracer",
    "__version__",
    "configure",
    "critical_path",
    "current_span",
    "current_trace_id",
    "flush",
    "get_tracer",
    "observe",
    "record_llm",
    "score",
    "set_tracer",
    "shutdown",
    "span",
    "span_tree",
]
