"""Build the static assets the GitHub Pages playground needs.

Two outputs matter:

1. ``demo.db`` and ``tracemind.zip`` power the *real* playground: Pyodide loads
   the actual package and runs the actual analysis kernel against an actual
   SQLite database in the browser. Nothing is mocked.
2. ``precomputed.json`` is the fallback. If Pyodide cannot load (offline, a
   locked-down network, a slow phone) the playground still answers, using
   output generated here by the same code. A demo that shows an error page
   when the CDN is blocked is a demo that fails in front of the one reviewer
   whose corporate proxy blocks CDNs.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import sqlite3
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
DB = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/pg.db")

sys.path.insert(0, str(ROOT))

from tracemind.alerts import evaluate  # noqa: E402
from tracemind.analysis import clustering, rootcause  # noqa: E402
from tracemind.analysis import sessions as sessions_mod  # noqa: E402
from tracemind.query import explain, parse, search  # noqa: E402
from tracemind.store import TraceStore  # noqa: E402

EXAMPLE_QUERIES = [
    "error:true order:cost limit:20",
    "cost>0.01 order:cost limit:20",
    "duration>5s order:duration limit:20",
    "model:gpt-4o-mini error:true limit:20",
    "error_class:timeout limit:20",
    "tool:search_docs error:true limit:20",
    "dim:retrieval.top_k=3 limit:20",
    "since:24h order:time limit:20",
]


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB)
    conn.execute("VACUUM")
    conn.close()
    shutil.copy(DB, ASSETS / "demo.db")

    # The package source, so Pyodide runs the real thing rather than a port.
    bundle = ASSETS / "tracemind.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted((ROOT / "tracemind").rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            zf.write(path, path.relative_to(ROOT).as_posix())

    store = TraceStore(str(DB))
    traces = store.query_traces(limit=5000)
    spans = store.query_spans(limit=50000)

    # Cluster exactly what the CLI and ``GET /api/clusters`` cluster: the spans
    # belonging to traces that actually failed, capped the same way. Passing the
    # full span set instead also picks up failing spans inside traces that later
    # recovered, which is a different question and gave the playground a cluster
    # count that contradicted the CLI output quoted in the README.
    failed = [trace for trace in traces if trace.status == "error"]
    failed_spans = []
    for trace in failed[:500]:
        failed_spans.extend(store.get_trace_spans(trace.trace_id))

    payload = {
        "generated_from": "tracemind demo dataset",
        "stats": store.stats(),
        "timeseries": store.timeseries(bucket_s=3600),
        "cost": rootcause.cost_breakdown(traces, store.query_spans(kind="llm", limit=100000)),
        "rootcause": rootcause.analyze(traces, spans_by_trace=None),
        "clusters": clustering.cluster_failures(failed_spans, traces),
        "sessions": sessions_mod.session_report(traces),
        "alerts": {"alerts": [a.to_dict() for a in evaluate(store)]},
        "queries": {},
    }
    for query in EXAMPLE_QUERIES:
        try:
            result = search(store, query)
            # The server adds this at request time; the fallback needs it baked in.
            result["explanation"] = explain(parse(query))
            payload["queries"][query] = result
        except Exception as exc:  # pragma: no cover - build-time only
            payload["queries"][query] = {"error": str(exc)}

    # ``_objects`` carries the live dataclasses for programmatic callers. They
    # re-serialise the entire dataset and would roughly double the download for
    # a browser that only ever reads the dict form.
    for section in ("clusters", "sessions"):
        payload[section].pop("_objects", None)

    # A handful of full traces so the waterfall view works offline too.
    payload["traces"] = []
    for trace in traces[:40]:
        record = trace.to_dict() if hasattr(trace, "to_dict") else dict(trace)
        record["spans"] = [
            s.to_dict() if hasattr(s, "to_dict") else dict(s)
            for s in store.get_trace_spans(record["trace_id"])
        ]
        payload["traces"].append(record)

    store.close()

    def default(obj):
        if hasattr(obj, "to_dict"):
            return obj.to_dict()
        if hasattr(obj, "value"):
            return obj.value
        if hasattr(obj, "__dict__"):
            return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
        return str(obj)

    out = ASSETS / "precomputed.json"
    out.write_text(json.dumps(payload, default=default, separators=(",", ":")))

    print("demo.db        ", (ASSETS / "demo.db").stat().st_size)
    print("tracemind.zip  ", bundle.stat().st_size)
    print("precomputed    ", out.stat().st_size)
    print("queries        ", len(payload["queries"]))
    written = json.loads(out.read_text())
    print("clusters       ", len(written["clusters"]["clusters"]))
    print("hypotheses     ", len(written["rootcause"]["hypotheses"]))
    print("traces         ", len(written["traces"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
