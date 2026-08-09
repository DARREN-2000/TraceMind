"""Framework and provider adapters.

Adapters are imported lazily: TraceMind must import cleanly on a machine with
none of these libraries installed, which is exactly the machine that runs the
test suite.
"""

from __future__ import annotations

from typing import Any

__all__ = ["anthropic", "instrument", "langchain", "litellm", "openai"]

_LAZY = ("openai", "anthropic", "litellm", "langchain")


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(name)


def __dir__() -> list:
    return sorted(set(list(globals()) + list(_LAZY)))


def instrument(client: Any, **kwargs: Any) -> Any:
    """Instrument a provider client, picking the adapter by shape.

    Duck typing rather than isinstance: it keeps the import lazy, and it works
    with the wrappers, proxies and gateway clients that real deployments use
    instead of a bare SDK object.
    """
    if hasattr(client, "messages") and not hasattr(client, "chat"):
        from . import anthropic as module
    else:
        from . import openai as module

    return module.instrument(client, **kwargs)
