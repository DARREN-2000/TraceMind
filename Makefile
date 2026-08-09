.PHONY: help test demo serve lint typecheck gate clean dist

PY ?= python3
DB ?= tracemind.db

help:
	@echo "make test       run the full test suite (no dependencies required)"
	@echo "make demo       generate 600 traces with a planted regression"
	@echo "make serve      run the collector, API and dashboard on :4318"
	@echo "make lint       ruff (requires the dev extra)"
	@echo "make typecheck  mypy (requires the dev extra)"
	@echo "make clean      remove databases, caches and build artifacts"

test:
	$(PY) -W ignore::ResourceWarning -m unittest discover -s tests -v

demo:
	$(PY) -m tracemind.cli --db $(DB) demo --reset
	$(PY) -m tracemind.cli --db $(DB) rootcause --outcome error

serve:
	$(PY) -m tracemind.cli --db $(DB) serve

lint:
	ruff check tracemind tests

typecheck:
	mypy tracemind

dist:
	$(PY) -m build

clean:
	rm -rf build dist *.egg-info .mypy_cache .ruff_cache
	find . -name '__pycache__' -type d -exec rm -rf {} +
	rm -f $(DB) $(DB)-wal $(DB)-shm
