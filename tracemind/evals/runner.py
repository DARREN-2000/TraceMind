"""Evaluation runner.

Runs a target function over a dataset, traces every case, scores the outputs
and persists everything into the same store as production traffic. That last
part is the design decision that matters: evals and production traces share a
schema, so the root-cause engine works identically on "why did CI fail" and
"why is prod failing", and an eval regression can be diffed against real
traffic instead of living in a separate silo.
"""

from __future__ import annotations

import concurrent.futures
import os
import subprocess
import time
import traceback
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..analysis import stats
from ..core import semconv
from ..core.model import EvalResult, RunMeta, SpanKind, Status
from ..sdk.exporters import MemoryExporter, MultiExporter, SqliteExporter
from ..sdk.processor import SimpleSpanProcessor
from ..sdk.tracer import Tracer, set_tracer
from ..store.store import TraceStore
from . import scorers as scorers_mod

TargetFn = Callable[..., Any]


@dataclass
class CaseOutcome:
    case_id: str
    trace_id: str
    output: Any
    duration_ms: float
    cost_usd: float
    error: str | None
    results: list[EvalResult] = field(default_factory=list)

    @property
    def mean_score(self) -> float:
        return stats.mean([result.score for result in self.results])

    @property
    def passed(self) -> bool:
        return bool(self.results) and all(result.passed for result in self.results)


@dataclass
class RunReport:
    run_id: str
    suite: str
    dataset_fingerprint: str
    outcomes: list[CaseOutcome]
    started_at: float
    finished_at: float
    git_sha: str | None = None
    branch: str | None = None

    @property
    def pass_rate(self) -> float:
        return (
            sum(1 for outcome in self.outcomes if outcome.passed) / len(self.outcomes)
            if self.outcomes
            else 0.0
        )

    @property
    def mean_score(self) -> float:
        return stats.mean([outcome.mean_score for outcome in self.outcomes])

    @property
    def error_rate(self) -> float:
        return (
            sum(1 for outcome in self.outcomes if outcome.error) / len(self.outcomes)
            if self.outcomes
            else 0.0
        )

    def per_scorer(self) -> dict[str, dict[str, float]]:
        grouped: dict[str, list[EvalResult]] = {}
        for outcome in self.outcomes:
            for result in outcome.results:
                grouped.setdefault(result.scorer, []).append(result)
        summary = {}
        for scorer, results in grouped.items():
            passes = sum(1 for result in results if result.passed)
            low, high = stats.wilson_interval(passes, len(results))
            summary[scorer] = {
                "mean_score": stats.mean([result.score for result in results]),
                "pass_rate": passes / len(results),
                "pass_rate_ci_low": low,
                "pass_rate_ci_high": high,
                "n": len(results),
            }
        return summary

    def failures(self, limit: int = 20) -> list[CaseOutcome]:
        return [outcome for outcome in self.outcomes if not outcome.passed][:limit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "suite": self.suite,
            "dataset_fingerprint": self.dataset_fingerprint,
            "git_sha": self.git_sha,
            "branch": self.branch,
            "cases": len(self.outcomes),
            "pass_rate": self.pass_rate,
            "mean_score": self.mean_score,
            "error_rate": self.error_rate,
            "duration_s": self.finished_at - self.started_at,
            "per_scorer": self.per_scorer(),
            "latency_ms": stats.describe([outcome.duration_ms for outcome in self.outcomes]),
            "cost_usd": stats.describe([outcome.cost_usd for outcome in self.outcomes]),
        }

    def summary(self) -> str:
        lines = [
            f"run {self.run_id}  suite={self.suite}  cases={len(self.outcomes)}",
            f"  pass rate   {self.pass_rate:.1%}",
            f"  mean score  {self.mean_score:.3f}",
            f"  error rate  {self.error_rate:.1%}",
            f"  p95 latency {stats.percentile([o.duration_ms for o in self.outcomes], 95):.0f} ms",
            f"  total cost  ${sum(o.cost_usd for o in self.outcomes):.4f}",
        ]
        for scorer, values in sorted(self.per_scorer().items()):
            lines.append(
                f"  - {scorer:<18} pass={values['pass_rate']:.1%} "
                f"[{values['pass_rate_ci_low']:.0%}-{values['pass_rate_ci_high']:.0%}] "
                f"score={values['mean_score']:.3f}"
            )
        return "\n".join(lines)


def _git(*args: str) -> str | None:
    try:
        return (
            subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, timeout=5)
            .decode()
            .strip()
        )
    except Exception:
        return None


def run(
    target: TargetFn,
    dataset: Any,
    scorers: Sequence[Any],
    *,
    store: TraceStore | None = None,
    db: str | None = None,
    suite: str = "default",
    run_id: str | None = None,
    concurrency: int = 4,
    service: str = "eval",
    environment: str = "eval",
    release: str | None = None,
    progress: bool = False,
) -> RunReport:
    """Execute ``target`` over ``dataset`` and score every output.

    ``target`` receives the case's ``input`` (or the whole case, if it accepts
    a single ``case`` parameter) and returns the model output. Exceptions are
    captured as failed cases rather than aborting the run: a suite that dies on
    case 3 of 200 tells you nothing about the other 197.
    """
    from .dataset import Dataset

    if not isinstance(dataset, Dataset):
        dataset = Dataset.from_list(list(dataset))

    run_id = run_id or f"run-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    owns_store = store is None
    store = store or TraceStore(db or os.getenv("TRACEMIND_DB", "tracemind.db"))

    exporter = MultiExporter(SqliteExporter(store.path), MemoryExporter())
    tracer = Tracer(
        service=service,
        environment=environment,
        release=release or _git("rev-parse", "--short", "HEAD") or "unknown",
        processor=SimpleSpanProcessor(exporter),
    )
    set_tracer(tracer)

    started = time.time()
    resolved_scorers = [
        scorers_mod.get(item) if isinstance(item, str) else item for item in scorers
    ]

    def execute(case: dict[str, Any]) -> CaseOutcome:
        case_id = str(case.get("id"))
        began = time.time()
        output: Any = None
        error: str | None = None
        trace_id = ""
        cost = 0.0
        with tracer.span(
            f"eval.{suite}",
            SpanKind.AGENT,
            {
                semconv.RUN_ID: run_id,
                semconv.CASE_ID: case_id,
                "tracemind.eval.suite": suite,
            },
            record_exception=False,
        ) as root:
            trace_id = root.trace_id
            try:
                output = _invoke(target, case)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                root.status = Status.ERROR
                root.status_message = error[:1000]
                root.set(semconv.ERROR_TYPE, type(exc).__name__)
                root.add_event(
                    "exception",
                    {"exception.stacktrace": traceback.format_exc()[-2000:]},
                )

        duration_ms = (time.time() - began) * 1000.0
        detail = store.get_trace(trace_id) or {}
        if detail:
            cost = float(detail["trace"].get("cost_usd") or 0.0)
            duration_ms = float(detail["trace"].get("duration_ms") or duration_ms)

        enriched = dict(case)
        enriched["_observed"] = {
            "duration_ms": duration_ms,
            "cost_usd": cost,
            "error": error,
            "trace_id": trace_id,
        }

        results: list[EvalResult] = []
        for scorer in resolved_scorers:
            try:
                result = scorer(output, enriched)
            except Exception as exc:  # a broken scorer must not kill the run
                result = EvalResult(
                    scorer=getattr(scorer, "name", getattr(scorer, "__name__", "scorer")),
                    score=0.0,
                    passed=False,
                    explanation=f"scorer raised: {type(exc).__name__}: {exc}",
                )
            result.run_id = run_id
            result.trace_id = trace_id
            result.case_id = case_id
            results.append(result)

        store.write_evals(results)
        return CaseOutcome(case_id, trace_id, output, duration_ms, cost, error, results)

    outcomes: list[CaseOutcome] = []
    if concurrency <= 1:
        for index, case in enumerate(dataset, start=1):
            outcomes.append(execute(case))
            if progress:
                print(f"  [{index}/{len(dataset)}] {outcomes[-1].case_id}", flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(execute, case): case for case in dataset}
            for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                outcomes.append(future.result())
                if progress:
                    print(f"  [{index}/{len(dataset)}] {outcomes[-1].case_id}", flush=True)

    tracer.flush()
    tracer.shutdown()  # releases the exporter's sqlite handles
    finished = time.time()

    report = RunReport(
        run_id=run_id,
        suite=suite,
        dataset_fingerprint=dataset.fingerprint(),
        outcomes=sorted(outcomes, key=lambda outcome: outcome.case_id),
        started_at=started,
        finished_at=finished,
        git_sha=_git("rev-parse", "HEAD"),
        branch=_git("rev-parse", "--abbrev-ref", "HEAD"),
    )
    store.write_run(
        RunMeta(
            run_id=run_id,
            suite=suite,
            label=dataset.name,
            git_sha=report.git_sha,
            branch=report.branch,
            created_at=started,
            case_count=len(outcomes),
            metadata={
                "dataset_fingerprint": report.dataset_fingerprint,
                "pass_rate": report.pass_rate,
                "mean_score": report.mean_score,
            },
        )
    )
    if owns_store:
        store.close()
    return report


def _invoke(target: TargetFn, case: dict[str, Any]) -> Any:
    """Call the target with whatever signature it happens to have."""
    import inspect

    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return target(case.get("input"))
    if "case" in parameters:
        return target(case=case) if len(parameters) == 1 else target(case.get("input"), case=case)
    if len(parameters) == 0:
        return target()
    return target(case.get("input"))
