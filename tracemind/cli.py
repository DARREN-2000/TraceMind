"""``tracemind`` command line interface.

Subcommands
-----------
``demo``       generate a realistic synthetic workload with a planted regression
``serve``      run the collector, JSON API and dashboard
``ingest``     load spans from a JSONL file into a database
``rootcause``  rank explanations for failures, latency or cost
``latency``    critical path and self-time for one trace
``cost``       spend breakdown
``drift``      compare two releases, environments or runs
``eval``       run an eval suite from a Python target
``gate``       compare two runs and exit non-zero on a real regression
``replay``     deterministic / counterfactual replay of a trace
``search``     TQL query over traces (error:true cost>0.01 last:24h)
``clusters``   group failures into recurring problems
``sessions``   conversation-level health
``alerts``     evaluate alert rules and deliver them
``tail``       follow traces live from a running collector
``curate``     turn production failures into an eval dataset
``runs``       list eval runs
``prune``      apply a retention window
``doctor``     environment and database self-check

Every subcommand supports ``--json`` so it can be piped into ``jq`` or a CI
step. Human output is the default because the primary consumer is a person
looking at a broken system at 2am.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from typing import Any

from . import __version__

DEFAULT_DB = os.getenv("TRACEMIND_DB", "tracemind.db")

BANNER = r"""
  _____                 __  __ _         _
 |_   _| _ __ _ __ ___ |  \/  (_)_ _  __| |
   | || '_/ _` / _/ -_)| |\/| | | ' \/ _` |
   |_||_| \__,_\__\___||_|  |_|_|_||_\__,_|   root-cause engine for LLM systems
"""


def _store(args: argparse.Namespace):
    from .store.store import TraceStore

    return TraceStore(args.db)


def _emit(payload: Any, args: argparse.Namespace, text: str = "") -> None:
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(text or json.dumps(payload, indent=2, default=str))


def _load_target(spec: str) -> Any:
    """Import ``module:attribute`` from the current working directory."""
    if ":" not in spec:
        raise SystemExit(f"target must be 'module:function' (got {spec!r}), e.g. app.agent:answer")
    module_name, attribute = spec.split(":", 1)
    sys.path.insert(0, os.getcwd())
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise SystemExit(f"could not import {module_name!r}: {exc}") from exc
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise SystemExit(f"{module_name!r} has no attribute {attribute!r}") from exc


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_demo(args: argparse.Namespace) -> int:
    from .demo.generate import generate

    return generate(args)


def cmd_serve(args: argparse.Namespace) -> int:
    from .server.app import serve

    serve(db=args.db, host=args.host, port=args.port, api_key=args.api_key)
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    from .core.model import Span

    store = _store(args)
    batch, total = [], 0
    with open(args.file, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            batch.append(Span.from_dict(json.loads(line)))
            if len(batch) >= 500:
                total += store.write_spans(batch)
                batch = []
    if batch:
        total += store.write_spans(batch)
    store.close()
    _emit({"ingested": total}, args, f"ingested {total} spans into {args.db}")
    return 0


def cmd_rootcause(args: argparse.Namespace) -> int:
    from .analysis import rootcause

    store = _store(args)
    since = time.time() - args.hours * 3600 if args.hours else None
    traces = store.query_traces(limit=args.limit, since=since)
    if not traces:
        print("no traces found— run 'tracemind demo' to generate a sample workload")
        return 1

    factory = rootcause.OUTCOMES[args.outcome]
    kwargs: dict[str, Any] = {}
    if args.threshold_ms:
        kwargs["threshold_ms"] = args.threshold_ms
    if args.threshold_usd:
        kwargs["threshold_usd"] = args.threshold_usd
    outcome = factory(**kwargs)

    spans_by_trace = {
        trace.trace_id: store.get_trace_spans(trace.trace_id) for trace in traces if outcome(trace)
    }
    report = rootcause.analyze(
        traces,
        outcome,
        outcome_name=args.outcome,
        spans_by_trace=spans_by_trace,
        min_support=args.min_support,
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, default=str))
    else:
        print(report.summary())
        if report.span_blame:
            print("\nWhere failures originate (deepest failing span, not the parent):")
            for entry in report.span_blame[:8]:
                print(
                    f"  {entry['count']:>4}x  {entry['span']:<28} "
                    f"kind={entry['kind']:<10} error={entry['error_class']}"
                )
        for warning in report.warnings:
            print(f"\nnote: {warning}")
    store.close()
    return 0


def cmd_latency(args: argparse.Namespace) -> int:
    from .analysis import rootcause

    store = _store(args)
    spans = store.get_trace_spans(args.trace_id)
    if not spans:
        print(f"trace {args.trace_id} not found")
        return 1
    breakdown = rootcause.latency_breakdown(spans)
    if args.json:
        print(json.dumps(breakdown, indent=2, default=str))
    else:
        print(f"trace {args.trace_id}  total {breakdown['total_ms']:.0f} ms\n")
        print("critical path:")
        for step in breakdown["critical_path"]:
            print(f"  {step['duration_ms']:>9.1f} ms  {step['kind']:<10} {step['name']}")
        print("\nself time (this is the operation to fix):")
        for entry in breakdown["self_time"][:10]:
            print(
                f"  {entry['self_ms']:>9.1f} ms  {entry['kind']:<10} {entry['name']}"
                f"  ({entry['duration_ms']:.0f} ms incl. children)"
            )
    store.close()
    return 0


def cmd_cost(args: argparse.Namespace) -> int:
    from .analysis import rootcause

    store = _store(args)
    since = time.time() - args.hours * 3600 if args.hours else None
    traces = store.query_traces(limit=args.limit, since=since)
    spans = store.query_spans(kind="llm", limit=100000, since=since)
    report = rootcause.cost_breakdown(traces, spans)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(f"total spend  ${report['total_usd']:.4f} across {len(traces)} traces\n")
        print(f"{'model':<28}{'calls':>8}{'cost':>12}{'share':>8}")
        for model, entry in report["per_model"].items():
            print(f"{model:<28}{entry['calls']:>8}{entry['cost_usd']:>12.4f}{entry['share']:>8.1%}")
        print(f"\ntop 3% of traces carry {report['top_3pct_share']:.0%} of the spend")
        print("\nmost expensive traces:")
        for item in report["most_expensive"][:5]:
            print(
                f"  ${item['cost_usd']:.5f}  {item['llm_calls']:>3} llm calls  "
                f"{item['trace_id'][:12]}  {item['root']}"
            )
    store.close()
    return 0


def cmd_drift(args: argparse.Namespace) -> int:
    from .analysis import drift

    store = _store(args)
    selector = {"release": "release", "environment": "environment", "run": "run_id"}[args.by]
    baseline = store.query_traces(limit=100000, **{selector: args.baseline})
    candidate = store.query_traces(limit=100000, **{selector: args.candidate})
    if not baseline or not candidate:
        print(f"need traces on both sides (baseline={len(baseline)}, candidate={len(candidate)})")
        return 1
    report = drift.compare(
        baseline,
        candidate,
        baseline_label=args.baseline,
        candidate_label=args.candidate,
    )
    inputs = drift.input_drift(baseline, candidate)
    if args.json:
        payload = report.to_dict()
        payload["input_drift"] = inputs
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(f"{args.baseline}  →  {args.candidate}\n")
        for comparison in report.comparisons:
            print("  " + comparison.line())
        print(f"\ninput drift: {inputs['verdict']}")
        print(
            f"  PSI(input tokens)={inputs['psi_input_tokens']:.3f} "
            f"({inputs['psi_input_tokens_label']}), "
            f"PSI(trace shape)={inputs['psi_trace_shape']:.3f}"
        )
        for warning in report.warnings:
            print(f"note: {warning}")
    store.close()
    return 0 if not report.regressions else 1


def cmd_eval(args: argparse.Namespace) -> int:
    from .evals import Dataset, runner, scorers

    target = _load_target(args.target)
    dataset = Dataset.load(args.dataset)
    selected = args.scorers or ["exact_match"]
    resolved = [scorers.get(name) for name in selected]

    report = runner.run(
        target,
        dataset,
        resolved,
        db=args.db,
        suite=args.suite or dataset.name,
        run_id=args.run_id,
        concurrency=args.concurrency,
        progress=not args.json,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, default=str))
    else:
        print("\n" + report.summary())
        failures = report.failures()
        if failures:
            print(f"\n{len(failures)} failing case(s):")
            for outcome in failures[:10]:
                worst = min(outcome.results, key=lambda item: item.score)
                print(
                    f"  {outcome.case_id:<24} {worst.scorer}={worst.score:.2f} "
                    f"{worst.explanation[:80]}"
                )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report.to_dict(), handle, indent=2, default=str)
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    from .evals.gate import GatePolicy, evaluate

    store = _store(args)
    policy = (
        GatePolicy.from_file(args.policy)
        if args.policy
        else (GatePolicy.strict() if args.strict else GatePolicy())
    )
    verdict = evaluate(store, args.baseline, args.candidate, policy)

    if args.json:
        print(json.dumps(verdict.to_dict(), indent=2, default=str))
    elif args.markdown:
        print(verdict.markdown())
    else:
        print(verdict.markdown())
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(verdict.markdown())
    store.close()
    return 0 if verdict.passed else 1


def cmd_replay(args: argparse.Namespace) -> int:
    from .replay.replay import Mutation, replay

    store = _store(args)
    mutation = Mutation(
        model=args.model,
        temperature=args.temperature,
        prompt_replace=tuple(args.prompt_replace) if args.prompt_replace else None,
    )
    target = _load_target(args.target) if args.target else None
    diff = replay(store, args.trace_id, target, mutation, strict=args.strict)
    if args.json:
        print(json.dumps(diff.to_dict(), indent=2, default=str))
    else:
        print(diff.summary())
    store.close()
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from .query import tql

    store = _store(args)
    query = " ".join(args.query)
    try:
        result = tql.search(store, query)
    except tql.TqlError as exc:
        print(f"bad query: {exc}", file=sys.stderr)
        return 2

    traces = result["traces"]

    if getattr(args, "export", None) == "csv":
        import csv

        writer = csv.writer(sys.stdout)
        writer.writerow(["trace_id", "root_name", "duration_ms", "cost_usd", "status"])
        for trace in traces:
            writer.writerow(
                [
                    trace.get("trace_id", ""),
                    trace.get("root_name", ""),
                    trace.get("duration_ms", 0),
                    trace.get("cost_usd", 0.0),
                    trace.get("status", ""),
                ]
            )
        return 0

    lines = [
        f"{result['matched']} trace(s) match: {tql.explain(query)}",
        "",
    ]
    for trace in traces:
        marker = "x" if trace["status"] == "error" else " "
        lines.append(
            f"  [{marker}] {trace['trace_id'][:16]}  {trace['root_name'][:34]:<34} "
            f"{trace['duration_ms']:>7.0f}ms  ${trace['cost_usd']:.5f}  "
            f"{trace['span_count']:>3} spans  {trace['release']}"
        )
    if not traces:
        lines.append("  (nothing matched - the query parsed fine, there is just no such trace)")
    _emit(result, args, "\n".join(lines))
    return 0


def cmd_clusters(args: argparse.Namespace) -> int:
    from .analysis import clustering

    store = _store(args)
    since = time.time() - args.hours * 3600 if args.hours else None
    traces = store.query_traces(limit=args.limit, since=since)
    failed = [trace for trace in traces if trace.status == "error"]
    if not failed:
        _emit(
            {"clusters": [], "failures": 0}, args, "no failures in this window - nothing to cluster"
        )
        return 0

    spans = []
    for trace in failed[: args.max_traces]:
        spans.extend(store.get_trace_spans(trace.trace_id))

    report = clustering.cluster_failures(spans, traces, threshold=args.threshold)
    objects = report.pop("_objects")
    lines = [report["summary"], ""]
    for cluster in objects:
        lines.append(cluster.explain())
        lines.append("")
    lines.append(
        "tip: 'tracemind rootcause' tells you what these failures have in common; "
        "clusters tell you how many different problems you actually have"
    )
    _emit(report, args, "\n".join(lines))
    return 0


def cmd_sessions(args: argparse.Namespace) -> int:
    from .analysis import sessions as sessions_mod

    store = _store(args)
    since = time.time() - args.hours * 3600 if args.hours else None
    traces = store.query_traces(limit=args.limit, since=since)
    report = sessions_mod.session_report(traces, top=args.top)
    objects = report.pop("_objects", [])

    if not report.get("sessions"):
        _emit(report, args, "\n".join(report.get("warnings", ["no sessions"])))
        return 0

    lines = [
        report["summary"],
        "",
        f"  turns per session   mean {report['mean_turns']:.1f}, p95 {report['p95_turns']:.0f}",
        f"  multi-turn share    {report['multi_turn_share']:.0%}",
        f"  ended on an error   {report['abandon_rate']:.0%}",
        "  rephrased a turn    "
        + (
            f"{report['rephrase_rate']:.0%} "
            f"(of {report['rephrase_measurable_sessions']} measurable)"
            if report["rephrase_rate"] is not None
            else "not measurable - no captured inputs"
        ),
        f"  cost per session    ${report['cost_per_session']:.4f} "
        f"(p95 ${report['p95_cost_per_session']:.4f})",
        "",
        "Conversations that went badly:",
    ]
    for session in [item for item in objects if item.struggled][: args.top]:
        lines.append("  " + session.explain())
    if not any(item.struggled for item in objects):
        lines.append("  none - every session ended cleanly")
    for warning in report.get("warnings", []):
        lines.append(f"\nnote: {warning}")
    _emit(report, args, "\n".join(lines))
    return 0


def cmd_alerts(args: argparse.Namespace) -> int:
    from .alerts import deliver, evaluate, sink_from_uri
    from .alerts import rules as rules_mod

    store = _store(args)
    if args.rules:
        ruleset = rules_mod.RuleSet.from_file(args.rules)
    else:
        ruleset = rules_mod.default_rules()

    if args.init:
        ruleset.save(args.init)
        print(f"wrote {len(ruleset)} default rule(s) to {args.init}")
        return 0

    alerts = evaluate(store, ruleset)
    sinks = [sink_from_uri(uri) for uri in (args.to or [])]
    delivery = None
    if sinks:
        delivery = deliver(alerts, sinks, store=store, rules=ruleset, force=args.force)

    payload = {
        "alerts": [alert.to_dict() for alert in alerts],
        "triggered": sum(1 for alert in alerts if alert.triggered),
        "delivery": delivery,
    }
    lines = [alert.explain() for alert in alerts]
    if delivery:
        lines.append(
            f"\ndelivered {len(delivery['sent'])}, suppressed {len(delivery['suppressed'])}"
        )
        for item in delivery["suppressed"]:
            lines.append(f"  {item['rule']}: {item['reason']}")
    _emit(payload, args, "\n".join(lines))
    # Exit 1 on a critical alert so this is usable as a cron/CI health check.
    return 1 if any(a.triggered and a.severity == "critical" for a in alerts) else 0


def cmd_tail(args: argparse.Namespace) -> int:
    """Follow traces from a running collector's SSE stream."""
    import urllib.error
    import urllib.request

    url = args.endpoint.rstrip("/") + "/api/stream?interval=" + str(args.interval)
    if args.errors:
        url += "&errors=1"
    request = urllib.request.Request(url)
    if args.api_key:
        request.add_header("Authorization", f"Bearer {args.api_key}")

    print(f"tailing {url}  (ctrl-c to stop)")
    try:
        with urllib.request.urlopen(request, timeout=None) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                trace = json.loads(line[6:])
                marker = "ERR " if trace.get("status") == "error" else "ok  "
                print(
                    f"{marker}{trace['trace_id'][:16]}  {str(trace.get('root_name'))[:34]:<34} "
                    f"{float(trace.get('duration_ms') or 0):>7.0f}ms  "
                    f"${float(trace.get('cost_usd') or 0):.5f}"
                )
    except urllib.error.URLError as exc:
        print(f"could not reach {args.endpoint}: {exc}", file=sys.stderr)
        print("is the collector running?  tracemind serve", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0


def cmd_curate(args: argparse.Namespace) -> int:
    """Turn real production traces into an eval dataset.

    The highest-value eval cases are the ones that already broke in production.
    Writing them by hand is why most teams have a 12-case eval suite that has
    not changed since the demo.
    """
    from .evals.dataset import Dataset

    store = _store(args)
    since = time.time() - args.hours * 3600 if args.hours else None
    if args.query:
        from .query import tql

        result = tql.search(store, " ".join(args.query))
        dataset = Dataset.from_traces(
            store,
            trace_ids=[trace["trace_id"] for trace in result["traces"]],
            name=args.name,
        )
    else:
        dataset = Dataset.from_traces(
            store,
            limit=args.limit,
            since=since,
            only_failures=args.failures,
            name=args.name,
        )
    if not dataset.cases:
        print(
            "no cases produced - traces need a recorded input on the root span "
            "(set tracemind.input, or run with capture_payloads enabled)",
            file=sys.stderr,
        )
        return 1
    dataset.save(args.out)
    payload = {
        "dataset": dataset.name,
        "cases": len(dataset.cases),
        "path": args.out,
        "fingerprint": dataset.fingerprint(),
    }
    _emit(
        payload,
        args,
        f"wrote {len(dataset.cases)} case(s) to {args.out} "
        f"(fingerprint {dataset.fingerprint()[:12]})\n"
        f"review the expected outputs before gating on them - these are recordings "
        f"of what happened, not of what should have happened",
    )
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    store = _store(args)
    stats = store.stats()

    if getattr(args, "json", False):
        print(json.dumps(stats, indent=2, default=str))
        store.close()
        return 0

    print(f"Total Traces: {stats.get('traces', 0)}")
    print(f"Total Cost: ${stats.get('cost_usd', 0):.4f}")
    error_rate = stats.get("error_rate", 0) * 100
    print(f"Error Rate: {error_rate:.2f}%")

    models = stats.get("models", [])
    if models:
        print("\nTop 3 Active Models:")
        for idx, model in enumerate(models[:3], 1):
            name = model.get("model", "unknown")
            calls = model.get("calls", 0)
            cost = model.get("cost_usd", 0)
            print(f"  {idx}. {name} (Calls: {calls}, Cost: ${cost:.4f})")

    store.close()
    return 0


def cmd_runs(args: argparse.Namespace) -> int:
    store = _store(args)
    runs = store.list_runs(limit=args.limit)
    if args.json:
        print(json.dumps(runs, indent=2, default=str))
    else:
        print(f"{'run_id':<34}{'suite':<16}{'cases':>7}{'pass':>8}{'score':>8}  branch")
        for run in runs:
            print(
                f"{run['run_id']:<34}{(run.get('suite') or ''):<16}"
                f"{run.get('case_count', 0):>7}"
                f"{(run.get('pass_rate') or 0):>8.1%}"
                f"{(run.get('mean_score') or 0):>8.3f}  {run.get('branch') or ''}"
            )
    store.close()
    return 0


def cmd_prune(args: argparse.Namespace) -> int:
    store = _store(args)
    removed = store.prune(older_than_days=args.days)
    if args.vacuum:
        store.vacuum()
    store.close()
    _emit({"removed": removed}, args, f"removed {removed} traces older than {args.days}d")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Self-check. Anything that can be wrong at 2am should be checkable."""
    checks: list[tuple[str, bool, str]] = []
    checks.append(("python", sys.version_info >= (3, 9), sys.version.split()[0]))

    import sqlite3

    checks.append(("sqlite3", True, sqlite3.sqlite_version))
    wal = False
    detail = ""
    try:
        store = _store(args)
        mode = store.conn.execute("PRAGMA journal_mode").fetchone()[0]
        wal = str(mode).lower() == "wal"
        counts = store.conn.execute(
            "SELECT (SELECT COUNT(*) FROM spans), (SELECT COUNT(*) FROM traces), "
            "(SELECT COUNT(*) FROM evals)"
        ).fetchone()
        detail = f"{counts[1]} traces / {counts[0]} spans / {counts[2]} eval results"
        size = os.path.getsize(store.path) / 1e6 if os.path.exists(store.path) else 0.0
        checks.append(("database", True, f"{args.db} — {detail} — {size:.1f} MB"))
        checks.append(("journal_mode=WAL", wal, str(mode)))
        store.close()
    except Exception as exc:
        checks.append(("database", False, f"{type(exc).__name__}: {exc}"))

    from .analysis.cost import PRICES

    checks.append(("price table", bool(PRICES), f"{len(PRICES)} models priced"))
    for optional in ("openai", "langchain"):
        try:
            importlib.import_module(optional)
            checks.append((f"integration:{optional}", True, "installed"))
        except ImportError:
            checks.append((f"integration:{optional}", True, "not installed (optional)"))

    print(f"TraceMind {__version__}")
    ok = True
    for name, passed, note in checks:
        ok = ok and passed
        print(f"  [{'ok' if passed else 'FAIL'}] {name:<22} {note}")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tracemind",
        description="Root-cause engine, evaluation harness and CI gate for LLM systems.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=BANNER,
    )
    parser.add_argument("--version", action="version", version=f"tracemind {__version__}")
    parser.add_argument("--db", default=DEFAULT_DB, help=f"database path (default: {DEFAULT_DB})")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="generate a synthetic workload with a planted regression")
    demo.add_argument("--traces", type=int, default=600)
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--reset", action="store_true", help="delete the database first")
    demo.set_defaults(func=cmd_demo)

    serve = sub.add_parser("serve", help="run the collector and dashboard")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=4318)
    serve.add_argument("--api-key", default=None, help="require a bearer token")
    serve.set_defaults(func=cmd_serve)

    ingest = sub.add_parser("ingest", help="load spans from a JSONL file")
    ingest.add_argument("file")
    ingest.set_defaults(func=cmd_ingest)

    root = sub.add_parser("rootcause", help="rank explanations for an outcome")
    root.add_argument("--outcome", choices=["error", "slow", "expensive"], default="error")
    root.add_argument("--hours", type=float, default=0.0, help="lookback window")
    root.add_argument("--limit", type=int, default=20000)
    root.add_argument("--min-support", type=int, default=5, dest="min_support")
    root.add_argument("--threshold-ms", type=float, default=None, dest="threshold_ms")
    root.add_argument("--threshold-usd", type=float, default=None, dest="threshold_usd")
    root.set_defaults(func=cmd_rootcause)

    latency = sub.add_parser("latency", help="critical path for one trace")
    latency.add_argument("trace_id")
    latency.set_defaults(func=cmd_latency)

    cost = sub.add_parser("cost", help="spend breakdown")
    cost.add_argument("--hours", type=float, default=0.0)
    cost.add_argument("--limit", type=int, default=20000)
    cost.set_defaults(func=cmd_cost)

    drift = sub.add_parser("drift", help="compare two populations")
    drift.add_argument("baseline")
    drift.add_argument("candidate")
    drift.add_argument("--by", choices=["release", "environment", "run"], default="release")
    drift.set_defaults(func=cmd_drift)

    evaluate = sub.add_parser("eval", help="run an eval suite")
    evaluate.add_argument("--target", required=True, help="module:function to evaluate")
    evaluate.add_argument("--dataset", required=True, help="path to .jsonl/.csv/.json")
    evaluate.add_argument("--scorers", nargs="*", default=None)
    evaluate.add_argument("--suite", default=None)
    evaluate.add_argument("--run-id", default=None, dest="run_id")
    evaluate.add_argument("--concurrency", type=int, default=4)
    evaluate.add_argument("--out", default=None, help="write the JSON report here")
    evaluate.set_defaults(func=cmd_eval)

    gate = sub.add_parser("gate", help="fail CI on a statistically significant regression")
    gate.add_argument("--baseline", required=True, help="baseline run id")
    gate.add_argument("--candidate", required=True, help="candidate run id")
    gate.add_argument("--policy", default=None, help="JSON policy file")
    gate.add_argument("--strict", action="store_true")
    gate.add_argument("--markdown", action="store_true", help="PR-comment format")
    gate.add_argument("--out", default=None)
    gate.set_defaults(func=cmd_gate)

    replay = sub.add_parser("replay", help="replay a trace, optionally with a change")
    replay.add_argument("trace_id")
    replay.add_argument("--target", default=None, help="module:function(input, session)")
    replay.add_argument("--model", default=None)
    replay.add_argument("--temperature", type=float, default=None)
    replay.add_argument(
        "--prompt-replace", nargs=2, default=None, dest="prompt_replace", metavar=("OLD", "NEW")
    )
    replay.add_argument("--strict", action="store_true", help="error on cassette misses")
    replay.set_defaults(func=cmd_replay)

    search = sub.add_parser(
        "search",
        help="query traces with TQL",
        description=(
            "TQL examples:\n"
            "  error:true last:24h\n"
            "  model:gpt-4o cost>0.01 order:cost limit:20\n"
            "  release:2026.7.3 dim:retrieval.top_k=15\n"
            '  span:parse_json "connection reset"'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    search.add_argument("query", nargs="*", help="TQL query")
    search.add_argument("--export", choices=["csv"], help="export format (e.g. csv)")
    search.set_defaults(func=cmd_search)

    clusters = sub.add_parser("clusters", help="group failures into recurring problems")
    clusters.add_argument("--hours", type=float, default=0.0)
    clusters.add_argument("--limit", type=int, default=5000)
    clusters.add_argument("--max-traces", dest="max_traces", type=int, default=500)
    clusters.add_argument(
        "--threshold",
        type=float,
        default=0.55,
        help="Jaccard similarity to treat two failures as the same problem",
    )
    clusters.set_defaults(func=cmd_clusters)

    sessions = sub.add_parser("sessions", help="conversation-level health")
    sessions.add_argument("--hours", type=float, default=0.0)
    sessions.add_argument("--limit", type=int, default=5000)
    sessions.add_argument("--top", type=int, default=10)
    sessions.set_defaults(func=cmd_sessions)

    alerts = sub.add_parser("alerts", help="evaluate alert rules and deliver them")
    alerts.add_argument("--rules", help="path to a rules JSON file")
    alerts.add_argument("--init", metavar="PATH", help="write the default rules to PATH and exit")
    alerts.add_argument(
        "--to", action="append", help="sink: '-' for stdout, an https webhook URL, or a file path"
    )
    alerts.add_argument("--force", action="store_true", help="ignore per-rule cooldowns")
    alerts.set_defaults(func=cmd_alerts)

    tail = sub.add_parser("tail", help="follow traces live from a running collector")
    tail.add_argument("--endpoint", default="http://127.0.0.1:4318")
    tail.add_argument("--interval", type=float, default=1.0)
    tail.add_argument("--errors", action="store_true", help="only failed traces")
    tail.add_argument("--api-key", dest="api_key")
    tail.set_defaults(func=cmd_tail)

    curate = sub.add_parser("curate", help="turn production traces into an eval dataset")
    curate.add_argument("--out", default="dataset.jsonl")
    curate.add_argument("--name", default="curated")
    curate.add_argument("--failures", action="store_true", help="only failed traces")
    curate.add_argument("--query", nargs="*", help="TQL query to select traces")
    curate.add_argument("--hours", type=float, default=0.0)
    curate.add_argument("--limit", type=int, default=200)
    curate.set_defaults(func=cmd_curate)

    runs = sub.add_parser("runs", help="list eval runs")
    runs.add_argument("--limit", type=int, default=25)
    runs.set_defaults(func=cmd_runs)

    prune = sub.add_parser("prune", help="apply a retention window")
    prune.add_argument("--days", type=float, default=30.0)
    prune.add_argument("--vacuum", action="store_true")
    prune.set_defaults(func=cmd_prune)

    summary = sub.add_parser("summary", help="high-level summary of the trace store")
    summary.set_defaults(func=cmd_summary)

    doctor = sub.add_parser("doctor", help="environment self-check")
    doctor.set_defaults(func=cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130
    except SystemExit:
        raise
    except Exception as exc:
        if os.getenv("TRACEMIND_VERBOSE"):
            raise
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
