"""HTTP collector, JSON API and dashboard host."""

from .app import create_server, serve

__all__ = ["create_server", "serve"]
