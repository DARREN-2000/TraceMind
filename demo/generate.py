"""Backwards-compatible shim: the generator lives in ``tracemind.demo``."""

from tracemind.demo.generate import *  # noqa: F403
from tracemind.demo.generate import main

if __name__ == "__main__":
    raise SystemExit(main())
