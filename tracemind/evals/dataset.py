"""Evaluation datasets.

A dataset is a list of dicts. That is on purpose: teams already have their
cases in a JSONL, a CSV export, or a Python list, and forcing them into a
proprietary object model is the reason most eval frameworks stay unused.

The only reserved keys are ``id``, ``input``, ``expected``, ``tags``,
and ``_observed`` (filled in by the runner with measured latency/cost/error).
Everything else is passed straight through to the scorers.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Dataset:
    name: str = "dataset"
    cases: list[dict[str, Any]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.cases)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.cases[index]

    # -- construction ----------------------------------------------------
    @classmethod
    def from_list(cls, cases: Iterable[dict[str, Any]], name: str = "inline") -> Dataset:
        return cls(name=name, cases=_ensure_ids(list(cases)))

    @classmethod
    def from_jsonl(cls, path: str | os.PathLike[str], name: str | None = None) -> Dataset:
        cases: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line or line.startswith("//"):
                    continue
                try:
                    cases.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
        return cls(name=name or os.path.basename(str(path)), cases=_ensure_ids(cases))

    @classmethod
    def from_csv(cls, path: str | os.PathLike[str], name: str | None = None) -> Dataset:
        with open(path, encoding="utf-8", newline="") as handle:
            cases = [dict(row) for row in csv.DictReader(handle)]
        return cls(name=name or os.path.basename(str(path)), cases=_ensure_ids(cases))

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Dataset:
        text = str(path)
        if text.endswith(".csv"):
            return cls.from_csv(path)
        if text.endswith(".json"):
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
            cases = payload["cases"] if isinstance(payload, dict) else payload
            return cls(name=os.path.basename(text), cases=_ensure_ids(list(cases)))
        return cls.from_jsonl(path)

    @classmethod
    def from_traces(
        cls,
        store: Any,
        *,
        limit: int = 100,
        only_failures: bool = False,
        name: str = "from-production",
        trace_ids: Sequence[str] | None = None,
        since: float | None = None,
    ) -> Dataset:
        """Mine an eval set out of real traffic.

        The highest-value dataset a team can have is the one made of the
        requests that actually broke, and it is the one nobody has time to
        build by hand. This turns production failures into regression cases in
        one call.
        """
        from ..core import semconv

        if trace_ids is not None:
            # Curating from a TQL result: keep the caller's selection and order.
            found = {trace.trace_id: trace for trace in store.query_traces(limit=100_000)}
            traces = [found[tid] for tid in trace_ids if tid in found]
        else:
            traces = store.query_traces(
                limit=limit, since=since, status="error" if only_failures else None
            )
        cases: list[dict[str, Any]] = []
        for trace in traces:
            detail = store.get_trace(trace.trace_id) or {}
            prompt = None
            completion = None
            for span in detail.get("spans", []):
                attributes = span.get("attributes") or {}
                prompt = prompt or attributes.get(semconv.LLM_PROMPT)
                completion = completion or attributes.get(semconv.LLM_COMPLETION)
            if prompt is None:
                continue
            cases.append(
                {
                    "id": trace.trace_id[:12],
                    "input": prompt,
                    "expected": completion,
                    "tags": ["production", trace.status],
                    "source_trace_id": trace.trace_id,
                }
            )
        return cls(name=name, cases=_ensure_ids(cases))

    # -- operations ------------------------------------------------------
    def filter(self, tag: str | None = None, **equals: Any) -> Dataset:
        def matches(case: dict[str, Any]) -> bool:
            if tag and tag not in (case.get("tags") or []):
                return False
            return all(case.get(key) == value for key, value in equals.items())

        return Dataset(name=f"{self.name}[filtered]", cases=[c for c in self.cases if matches(c)])

    def sample(self, n: int, seed: int = 1337) -> Dataset:
        """Deterministic subsample — a flaky eval set makes a flaky gate."""
        rng = random.Random(seed)
        cases = list(self.cases)
        rng.shuffle(cases)
        return Dataset(name=f"{self.name}[n={n}]", cases=cases[:n])

    def split(self, ratio: float = 0.5, seed: int = 1337) -> tuple[Dataset, Dataset]:
        rng = random.Random(seed)
        cases = list(self.cases)
        rng.shuffle(cases)
        cut = int(len(cases) * ratio)
        return (
            Dataset(name=f"{self.name}[a]", cases=cases[:cut]),
            Dataset(name=f"{self.name}[b]", cases=cases[cut:]),
        )

    def save(self, path: str | os.PathLike[str]) -> None:
        parent = os.path.dirname(os.path.abspath(str(path)))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            for case in self.cases:
                handle.write(json.dumps(case, default=str) + "\n")

    def fingerprint(self) -> str:
        """Stable hash of the case set.

        Comparing two runs that used different datasets is meaningless, so the
        gate refuses to do it. This is the value it compares.
        """
        digest = hashlib.sha256()
        for case in sorted(self.cases, key=lambda item: str(item.get("id"))):
            payload = {k: v for k, v in case.items() if not k.startswith("_")}
            digest.update(json.dumps(payload, sort_keys=True, default=str).encode())
        return digest.hexdigest()[:16]


def _ensure_ids(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give every case a stable id derived from its content when missing."""
    seen: set[str] = set()
    for index, case in enumerate(cases):
        case_id = str(case.get("id") or case.get("case_id") or "").strip()
        if not case_id:
            basis = json.dumps(
                {k: v for k, v in case.items() if not k.startswith("_")},
                sort_keys=True,
                default=str,
            )
            case_id = f"case-{hashlib.sha256(basis.encode()).hexdigest()[:8]}"
        while case_id in seen:
            case_id = f"{case_id}-{index}"
        seen.add(case_id)
        case["id"] = case_id
    return cases
