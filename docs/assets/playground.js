/* TraceMind playground.
 *
 * Two engines, one interface:
 *
 *   "python"      Pyodide loads the real tracemind package and opens the real
 *                 demo SQLite database. Every number is computed live.
 *   "precomputed" A JSON file built by scripts/build_site.py using the same
 *                 code. Used when Pyodide cannot load: offline, blocked CDN,
 *                 locked-down corporate proxy, or a phone that should not be
 *                 asked to download 10MB of WebAssembly.
 *
 * The fallback is not decoration. A portfolio demo that shows a stack trace to
 * the one reviewer whose network blocks jsdelivr has failed at its only job.
 */

(function () {
  "use strict";

  var PYODIDE_CDN = "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/";

  var state = {
    engine: null,      // "python" | "precomputed"
    pyodide: null,
    pre: null,         // precomputed payload
    booted: false,
    lastQuery: null,
  };

  // -- tiny dom helpers --------------------------------------------------

  function $(id) { return document.getElementById(id); }

  function esc(value) {
    return String(value === null || value === undefined ? "" : value)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function money(n) {
    if (n === null || n === undefined) return "-";
    return "$" + Number(n).toFixed(Number(n) < 1 ? 4 : 2);
  }

  function ms(n) {
    if (n === null || n === undefined) return "-";
    n = Number(n);
    return n >= 1000 ? (n / 1000).toFixed(2) + " s" : Math.round(n) + " ms";
  }

  function pct(n, digits) {
    if (n === null || n === undefined) return "unknown";
    return (Number(n) * 100).toFixed(digits === undefined ? 1 : digits) + "%";
  }

  function pval(p) {
    if (p === null || p === undefined) return "-";
    p = Number(p);
    if (p < 0.000001) return p.toExponential(1);
    if (p < 0.001) return p.toFixed(6);
    return p.toFixed(4);
  }

  function shortId(id) { return String(id || "").slice(0, 12); }

  function when(ts) {
    if (!ts) return "-";
    return new Date(Number(ts) * 1000).toISOString().replace("T", " ").slice(0, 19);
  }

  function log(message, cls) {
    var box = $("boot-log");
    if (!box) return;
    var line = document.createElement("div");
    if (cls) line.className = cls;
    line.textContent = message;
    box.appendChild(line);
    box.scrollTop = box.scrollHeight;
  }

  function progress(value) {
    var bar = $("boot-bar");
    if (bar) bar.style.width = value + "%";
  }

  // -- boot --------------------------------------------------------------

  function loadScript(src) {
    return new Promise(function (resolve, reject) {
      var tag = document.createElement("script");
      tag.src = src;
      tag.onload = resolve;
      tag.onerror = function () { reject(new Error("failed to load " + src)); };
      document.head.appendChild(tag);
    });
  }

  function fetchBuffer(url) {
    return fetch(url).then(function (response) {
      if (!response.ok) throw new Error(url + " -> HTTP " + response.status);
      return response.arrayBuffer();
    });
  }

  function loadPrecomputed() {
    if (state.pre) return Promise.resolve(state.pre);
    return fetch("assets/precomputed.json")
      .then(function (r) {
        if (!r.ok) throw new Error("precomputed.json -> HTTP " + r.status);
        return r.json();
      })
      .then(function (data) { state.pre = data; return data; });
  }

  var PY_BOOTSTRAP = [
    "import io, json, sys, zipfile",
    "zipfile.ZipFile(io.BytesIO(open('/tracemind.zip','rb').read())).extractall('/pkg')",
    "sys.path.insert(0, '/pkg')",
    "from tracemind.store import TraceStore",
    "from tracemind.analysis import rootcause, clustering, drift",
    "from tracemind.analysis import sessions as sessions_mod",
    "from tracemind.query import search, explain, parse",
    "from tracemind.alerts import evaluate, default_rules",
    "store = TraceStore('/demo.db')",
    "traces = store.query_traces(limit=5000)",
    "spans = store.query_spans(limit=50000)",
    "def _default(o):",
    "    if hasattr(o, 'to_dict'): return o.to_dict()",
    "    if hasattr(o, 'value'): return o.value",
    "    return str(o)",
    "def dumps(obj): return json.dumps(obj, default=_default)",
    "len(traces)",
  ].join("\n");

  function bootPython() {
    log("fetching pyodide runtime...");
    progress(8);
    return loadScript(PYODIDE_CDN + "pyodide.js")
      .then(function () {
        log("starting python", "ok");
        progress(24);
        return window.loadPyodide({ indexURL: PYODIDE_CDN });
      })
      .then(function (pyodide) {
        state.pyodide = pyodide;
        log("python " + pyodide.version + " ready", "ok");
        progress(52);
        log("downloading tracemind package and demo database...");
        return Promise.all([
          fetchBuffer("assets/tracemind.zip"),
          fetchBuffer("assets/demo.db"),
        ]);
      })
      .then(function (buffers) {
        progress(78);
        state.pyodide.FS.writeFile("/tracemind.zip", new Uint8Array(buffers[0]));
        state.pyodide.FS.writeFile("/demo.db", new Uint8Array(buffers[1]));
        log("package " + Math.round(buffers[0].byteLength / 1024) + " KB, database "
            + Math.round(buffers[1].byteLength / 1024) + " KB", "ok");
        log("importing tracemind and opening the store...");
        return state.pyodide.runPythonAsync(PY_BOOTSTRAP);
      })
      .then(function (count) {
        progress(100);
        log("loaded " + count + " traces from the real store", "ok");
        state.engine = "python";
      });
  }

  function py(code) {
    return state.pyodide.runPythonAsync(code);
  }

  function pyJson(expression) {
    return py("dumps(" + expression + ")").then(function (text) {
      return JSON.parse(text);
    });
  }

  function boot() {
    var skipped = false;
    $("boot-skip").addEventListener("click", function () {
      skipped = true;
      log("skipping python, using precomputed results");
      finish("precomputed");
    });

    bootPython()
      .then(function () {
        if (!skipped) finish("python");
      })
      .catch(function (error) {
        if (skipped) return;
        log(String(error && error.message ? error.message : error), "bad");
        log("falling back to precomputed results", "bad");
        finish("precomputed");
      });
  }

  function finish(engine) {
    if (state.booted) return;
    state.booted = true;
    state.engine = engine;

    var badge = $("engine-badge");
    var detail = $("engine-detail");
    if (engine === "python") {
      badge.className = "pill ok";
      badge.textContent = "live python engine";
      detail.innerHTML = "Engine: real tracemind<br>running in Pyodide<br>600 traces / 3844 spans";
      $("repl-unavailable").hidden = true;
      $("repl-ui").hidden = false;
    } else {
      badge.className = "pill warn";
      badge.textContent = "precomputed results";
      detail.innerHTML = "Engine: precomputed<br>same code, run at build time<br>600 traces / 3844 spans";
      $("repl-unavailable").hidden = false;
      $("repl-ui").hidden = true;
    }

    loadPrecomputed()
      .catch(function () { return null; })
      .then(function () {
        $("boot").hidden = true;
        $("shell").hidden = false;
        renderOverview();
      });
  }

  // -- navigation --------------------------------------------------------

  var RENDERED = {};
  var RENDERERS = {
    overview: renderOverview,
    rootcause: renderRootCause,
    clusters: renderClusters,
    sessions: renderSessions,
    alerts: renderAlerts,
    search: renderSearch,
    trace: renderTrace,
    repl: renderRepl,
  };

  document.addEventListener("click", function (event) {
    var button = event.target.closest(".nav");
    if (!button) return;
    var view = button.dataset.view;
    document.querySelectorAll(".nav").forEach(function (n) { n.classList.remove("active"); });
    button.classList.add("active");
    document.querySelectorAll(".view").forEach(function (section) {
      section.hidden = section.id !== "view-" + view;
    });
    if (!RENDERED[view]) {
      RENDERED[view] = true;
      RENDERERS[view]();
    }
  });

  function busy(node, message) {
    node.innerHTML = '<div class="empty"><span class="spin"></span> ' + esc(message) + "</div>";
  }

  // -- overview ----------------------------------------------------------

  function renderOverview() {
    var pre = state.pre || {};
    var stats = pre.stats || {};
    var cost = pre.cost || {};

    $("ov-cards").innerHTML = [
      kpi("traces", stats.traces, "", "in the dataset"),
      kpi("error rate", pct(stats.error_rate), "", (stats.errors || 0) + " failures"),
      kpi("p95 latency", ms(stats.p95_duration_ms), "", "p50 " + ms(stats.p50_duration_ms)),
      kpi("spend", money(stats.cost_usd), "", (stats.llm_calls || 0) + " llm calls"),
      kpi("tokens", fmtInt(stats.tokens), "", "input + output"),
    ].join("");

    var series = pre.timeseries || [];
    var peak = series.reduce(function (max, row) {
      return Math.max(max, Number(row.traces || 0));
    }, 1);
    $("ov-chart").innerHTML = series.map(function (row) {
      var total = Number(row.traces || 0);
      var errors = Number(row.errors || 0);
      var height = Math.round((total / peak) * 140);
      var errorHeight = total ? Math.round(height * (errors / total)) : 0;
      return '<div class="col" title="' + esc(when(row.bucket || row.start_time)) + ": "
        + total + " traces, " + errors + ' errors">'
        + '<div class="err-bar" style="height:' + errorHeight + 'px"></div>'
        + '<div class="ok-bar" style="height:' + (height - errorHeight) + 'px"></div>'
        + "</div>";
    }).join("");

    var models = cost.per_model || {};
    var rows = Object.keys(models).map(function (name) {
      var entry = models[name];
      return "<tr><td class='mono'>" + esc(name) + "</td><td class='num'>" + entry.calls
        + "</td><td class='num'>" + money(entry.cost_usd) + "</td><td class='num'>"
        + pct(entry.share) + "</td></tr>";
    }).join("");
    $("ov-cost").innerHTML = "<table class='t'><tr><th>model</th><th class='num'>calls</th>"
      + "<th class='num'>cost</th><th class='num'>share</th></tr>" + rows + "</table>";
  }

  function kpi(label, value, unit, note) {
    return '<div class="kpi"><div class="label">' + esc(label) + '</div><div class="value">'
      + esc(value === null || value === undefined ? "-" : value) + esc(unit || "")
      + '</div><div class="note">' + esc(note || "") + "</div></div>";
  }

  function fmtInt(n) {
    if (n === null || n === undefined) return "-";
    return Number(n).toLocaleString("en-US");
  }

  // -- root cause --------------------------------------------------------

  function renderRootCause() {
    $("rc-run").addEventListener("click", runRootCause);
    runRootCause();
  }

  function runRootCause() {
    var outcome = $("rc-outcome").value;
    var target = $("rc-results");
    busy(target, "testing every dimension...");
    $("rc-summary").innerHTML = "";
    var started = performance.now();

    var work;
    if (state.engine === "python") {
      work = pyJson("rootcause.analyze(traces, outcome=rootcause.OUTCOMES['" + outcome
        + "'], outcome_name='" + outcome + "')");
    } else if (outcome === "error") {
      work = Promise.resolve((state.pre || {}).rootcause);
    } else {
      work = Promise.reject(new Error(
        "Only the error outcome is precomputed. The live Python engine can run every outcome."));
    }

    work.then(function (report) {
      var elapsed = Math.round(performance.now() - started);
      $("rc-timing").textContent = state.engine === "python"
        ? "computed in " + elapsed + " ms in your browser"
        : "precomputed at build time";
      showRootCause(report, outcome);
    }).catch(function (error) {
      target.innerHTML = '<div class="explain bad">' + esc(error.message) + "</div>";
    });
  }

  function showRootCause(report, outcome) {
    if (!report) {
      $("rc-results").innerHTML = '<div class="empty">No report available.</div>';
      return;
    }
    $("rc-summary").innerHTML = '<div class="cards">'
      + kpi("traces", report.total, "", "analysed")
      + kpi(outcome, report.affected, "", pct(report.baseline_rate) + " baseline")
      + kpi("dimensions", report.tested_dimensions, "", "tested")
      + kpi("hypotheses", (report.hypotheses || []).length, "", "after correction")
      + "</div>";

    var list = report.hypotheses || [];
    if (!list.length) {
      $("rc-results").innerHTML = '<div class="explain">No dimension is significantly '
        + 'associated with this outcome. That is a real answer, and a tool that invented one '
        + 'anyway would be worse than useless.</div>';
      return;
    }

    $("rc-results").innerHTML = list.map(function (h, index) {
      var rate = Number(h.outcome_rate || 0);
      var base = Number(h.baseline_rate || 0);
      // The engine reports q_significant: significance AFTER Benjamini-Hochberg
      // correction, which is the only version worth showing a user.
      var significant = h.q_significant === true
        || (h.q_significant === undefined && Number(h.p_value) < 0.05);
      return '<div class="hyp' + (index === 0 ? " top" : "") + '">'
        + '<div class="hyp-h">'
        + '<span class="hyp-rank">#' + (index + 1) + "</span>"
        + '<span class="hyp-dim">' + esc(h.dimension) + " = <b>" + esc(h.value) + "</b></span>"
        + '<span class="pill ' + (significant ? "ok" : "warn") + '">'
        + (significant ? "significant" : "not significant") + "</span>"
        + (h.confounded_with && h.confounded_with.length
            ? '<span class="pill warn">confounded</span>' : "")
        + "</div>"
        + '<div class="hyp-metrics">'
        + metric("rate", pct(rate) + " vs " + pct(base))
        + metric("lift", (Number(h.lift) >= 999 ? "inf" : Number(h.lift).toFixed(2) + "x"))
        + metric("coverage", pct(h.coverage))
        + metric("support", h.support)
        + metric("p-value", pval(h.p_value))
        + "</div>"
        + '<div class="hyp-bar"><i style="width:' + Math.min(100, rate * 100) + '%"></i></div>'
        + '<div class="hyp-why">' + explainHypothesis(h, outcome) + "</div>"
        + "</div>";
    }).join("");
  }

  function metric(label, value) {
    return "<div>" + esc(label) + "<span>" + esc(value) + "</span></div>";
  }

  function explainHypothesis(h, outcome) {
    var lift = Number(h.lift) >= 999 ? "infinitely" : Number(h.lift).toFixed(2) + " times";
    var text = "Traces where <b>" + esc(h.dimension) + "</b> is <b>" + esc(h.value)
      + "</b> are " + lift + " more likely to be " + esc(outcome)
      + ", and this group accounts for <b>" + pct(h.coverage) + "</b> of all "
      + esc(outcome) + " traces (n=" + esc(h.support) + ").";
    if (h.confounded_with && h.confounded_with.length) {
      text += " It moves together with <b>" + esc(h.confounded_with.join(", "))
        + "</b>, so these cannot be told apart in this data.";
    }
    if (h.note) text += " " + esc(h.note);
    if (h.ci_low !== undefined && h.ci_low !== null) {
      text += " 95% CI on the rate difference: " + pct(h.ci_low) + " to " + pct(h.ci_high) + ".";
    }
    return text;
  }

  // -- clusters ----------------------------------------------------------

  function renderClusters() {
    var slider = $("cl-threshold");
    slider.addEventListener("input", function () {
      $("cl-threshold-v").textContent = slider.value;
    });
    $("cl-run").addEventListener("click", runClusters);
    runClusters();
  }

  function runClusters() {
    var target = $("cl-results");
    busy(target, "normalising messages and merging near-duplicates...");
    var threshold = $("cl-threshold").value;

    var work = state.engine === "python"
      ? pyJson("clustering.cluster_failures(spans, traces, threshold=" + threshold + ")")
      : Promise.resolve((state.pre || {}).clusters);

    work.then(function (report) {
      report = report || {};
      $("cl-summary").innerHTML = '<div class="explain">' + esc(report.summary || "")
        + (state.engine !== "python"
            ? " <em>Precomputed at the default threshold; the live engine reclusters on demand.</em>"
            : "")
        + "</div>";
      var clusters = report.clusters || [];
      if (!clusters.length) {
        target.innerHTML = '<div class="empty">No failures to cluster.</div>';
        return;
      }
      target.innerHTML = "<table class='t'><tr><th>problem</th><th class='num'>count</th>"
        + "<th class='num'>share</th><th class='num'>cost</th><th>trend</th><th>first seen</th></tr>"
        + clusters.map(function (c) {
          var trend = c.trend === "growing" ? "error" : (c.trend === "new" ? "warn" : "");
          return "<tr><td><div>" + esc(c.label) + "</div>"
            + "<div class='mono' style='color:var(--muted);font-size:11px'>" + esc(c.cluster_id)
            + " &middot; " + esc(c.signature).slice(0, 90) + "</div></td>"
            + "<td class='num'>" + c.count + "</td>"
            + "<td class='num'>" + pct(c.share) + "</td>"
            + "<td class='num'>" + money(c.cost_usd) + "</td>"
            + "<td><span class='pill " + trend + "'>" + esc(c.trend) + "</span>"
            + (c.is_new ? " <span class='pill warn'>new</span>" : "") + "</td>"
            + "<td class='mono' style='font-size:11px'>" + esc(when(c.first_seen)) + "</td></tr>";
        }).join("") + "</table>";
    }).catch(function (error) {
      target.innerHTML = '<div class="explain bad">' + esc(error.message) + "</div>";
    });
  }

  // -- sessions ----------------------------------------------------------

  function renderSessions() {
    var work = state.engine === "python"
      ? pyJson("sessions_mod.session_report(traces)")
      : Promise.resolve((state.pre || {}).sessions);

    work.then(function (report) {
      report = report || {};
      var rephrase = report.rephrase_rate === null || report.rephrase_rate === undefined
        ? "unknown" : pct(report.rephrase_rate);
      $("se-cards").innerHTML = [
        kpi("sessions", report.sessions, "", "mean " + Number(report.mean_turns || 0).toFixed(1) + " turns"),
        kpi("multi-turn", pct(report.multi_turn_share), "", "more than one turn"),
        kpi("struggle rate", pct(report.struggle_rate), "", "any struggle signal"),
        kpi("abandon rate", pct(report.abandon_rate), "", "ended on a failure"),
        kpi("rephrase rate", rephrase, "",
            (report.rephrase_measurable_sessions || 0) + " of " + (report.sessions || 0) + " measurable"),
        kpi("cost / session", money(report.cost_per_session), "", "p95 " + money(report.p95_cost_per_session)),
      ].join("");

      var warnings = report.warnings || [];
      $("se-warnings").innerHTML = warnings.length
        ? '<div class="explain"><b>Measurement warnings.</b> ' + warnings.map(esc).join(" ") + "</div>"
        : "";

      var worst = report.worst || [];
      $("se-table").innerHTML = worst.length
        ? "<table class='t'><tr><th>session</th><th class='num'>turns</th>"
          + "<th class='num'>failed</th><th class='num'>cost</th><th>signals</th></tr>"
          + worst.map(function (s) {
            return "<tr><td class='mono'>" + esc(shortId(s.session_id)) + "</td>"
              + "<td class='num'>" + esc(s.turns) + "</td>"
              + "<td class='num'>" + esc(s.failed_turns) + "</td>"
              + "<td class='num'>" + money(s.cost_usd) + "</td>"
              + "<td>" + (s.signals || []).map(function (x) {
                  return "<span class='pill warn'>" + esc(x) + "</span>";
                }).join(" ") + "</td></tr>";
          }).join("") + "</table>"
        : '<div class="empty">No struggling sessions.</div>';
    }).catch(function (error) {
      $("se-table").innerHTML = '<div class="explain bad">' + esc(error.message) + "</div>";
    });
  }

  // -- alerts ------------------------------------------------------------

  function renderAlerts() {
    var target = $("al-results");
    busy(target, "evaluating rules against their baselines...");

    var work = state.engine === "python"
      ? pyJson("[a.to_dict() for a in evaluate(store)]")
      : loadPrecomputed().then(function (pre) { return (pre.alerts || {}).alerts || []; });

    work.then(function (alerts) {
      if (!alerts || !alerts.length) {
        target.innerHTML = '<div class="empty">No rules configured.</div>';
        return;
      }
      target.innerHTML = alerts.map(function (a) {
        return '<div class="hyp">'
          + '<div class="hyp-h">'
          + '<span class="pill ' + (a.triggered ? "error" : "ok") + '">'
          + (a.triggered ? "firing" : "ok") + "</span>"
          + '<span class="hyp-dim">' + esc(a.rule) + "</span>"
          + '<span class="pill">' + esc(a.severity) + "</span>"
          + '<span class="pill info">' + esc(a.metric) + "</span>"
          + "</div>"
          + '<div class="hyp-why">' + esc(a.message) + "</div>"
          + '<div class="hyp-metrics" style="margin-top:12px">'
          + metric("value", a.value === null ? "-" : Number(a.value).toFixed(4))
          + metric("baseline", a.baseline === null ? "-" : Number(a.baseline).toFixed(4))
          + metric("threshold", a.threshold)
          + metric("samples", a.samples)
          + metric("window", Math.round(Number(a.window_s || 0) / 60) + " min")
          + "</div>"
          + (a.hypotheses && a.hypotheses.length
              ? '<div class="hyp-why" style="margin-top:10px"><b>Likely cause:</b> '
                + a.hypotheses.map(function (h) {
                    return esc(h.dimension) + "=" + esc(h.value);
                  }).join(", ") + "</div>"
              : "")
          + "</div>";
      }).join("");
    }).catch(function (error) {
      target.innerHTML = '<div class="explain bad">' + esc(error.message) + "</div>";
    });
  }

  // -- TQL console -------------------------------------------------------

  var EXAMPLES = [
    "error:true order:cost limit:20",
    "cost>0.01 order:cost limit:20",
    "duration>5s order:duration limit:20",
    "model:gpt-4o-mini error:true limit:20",
    "error_class:timeout limit:20",
    "tool:search_docs error:true limit:20",
    "dim:retrieval.top_k=3 limit:20",
    "since:24h order:time limit:20",
    "modle:gpt-4o",
  ];

  function renderSearch() {
    $("q-examples").innerHTML = EXAMPLES.map(function (q) {
      var isTypo = q.indexOf("modle") === 0;
      return '<button class="chip" data-q="' + esc(q) + '">' + esc(q)
        + (isTypo ? " (a deliberate typo)" : "") + "</button>";
    }).join("");

    $("q-examples").addEventListener("click", function (event) {
      var chip = event.target.closest(".chip");
      if (!chip) return;
      $("q-input").value = chip.dataset.q;
      runQuery();
    });

    $("q-run").addEventListener("click", runQuery);
    $("q-input").addEventListener("keydown", function (event) {
      if (event.key === "Enter") runQuery();
    });

    runQuery();
  }

  function runQuery() {
    var query = $("q-input").value.trim();
    if (!query) return;
    var results = $("q-results");
    busy(results, "compiling to parameterised SQL...");
    $("q-explain").innerHTML = "";

    var work;
    if (state.engine === "python") {
      var literal = JSON.stringify(query);
      work = py(
        "try:\n" +
        "    _r = dumps(search(store, " + literal + "))\n" +
        "except Exception as exc:\n" +
        "    _r = json.dumps({'error': str(exc)})\n" +
        "_r"
      ).then(JSON.parse);
    } else {
      work = loadPrecomputed().then(function (pre) {
        var hit = (pre.queries || {})[query];
        if (hit) return hit;
        if (query.indexOf("modle") === 0) {
          return { error: "unknown field 'modle'; did you mean 'model'?" };
        }
        return {
          error: "This exact query was not precomputed. The live Python engine runs any query; "
            + "try one of the examples above, or reload to retry loading Python.",
        };
      });
    }

    work.then(function (result) {
      if (result.error) {
        $("q-explain").innerHTML = '<div class="explain bad"><b>Rejected.</b> ' + esc(result.error)
          + " <br><br>A misspelled field returns an error, never an empty result set. "
          + "Silently returning zero rows is how tools convince you a problem disappeared.</div>";
        results.innerHTML = "";
        return;
      }
      $("q-explain").innerHTML = '<div class="explain"><b>' + esc(result.matched)
        + " trace(s) match.</b> " + esc(result.explanation || result.query || "")
        + "</div>";
      var traces = result.traces || [];
      results.innerHTML = traces.length ? traceTable(traces)
        : '<div class="empty">No traces matched. The query was valid; the data simply has none.</div>';
    }).catch(function (error) {
      results.innerHTML = '<div class="explain bad">' + esc(error.message) + "</div>";
    });
  }

  function traceTable(traces) {
    return "<table class='t'><tr><th>trace</th><th>root</th><th>status</th>"
      + "<th class='num'>duration</th><th class='num'>cost</th><th class='num'>tokens</th>"
      + "<th>model</th><th>when</th></tr>"
      + traces.map(function (t) {
        var failed = t.status === "error" || t.failed || Number(t.error_count) > 0;
        return "<tr><td class='mono'>" + esc(shortId(t.trace_id)) + "</td>"
          + "<td class='mono'>" + esc(t.root_name) + "</td>"
          + "<td><span class='pill " + (failed ? "error" : "ok") + "'>"
          + (failed ? "error" : "ok") + "</span></td>"
          + "<td class='num'>" + ms(t.duration_ms) + "</td>"
          + "<td class='num'>" + money(t.cost_usd) + "</td>"
          + "<td class='num'>" + fmtInt((t.input_tokens || 0) + (t.output_tokens || 0)) + "</td>"
          + "<td class='mono' style='font-size:11.5px'>" + esc((t.models || []).join(", ")) + "</td>"
          + "<td class='mono' style='font-size:11px'>" + esc(when(t.start_time)) + "</td></tr>";
      }).join("") + "</table>";
  }

  // -- trace waterfall ---------------------------------------------------

  function renderTrace() {
    var select = $("tr-select");

    function fill(traces) {
      select.innerHTML = traces.map(function (t) {
        var failed = t.status === "error" || Number(t.error_count) > 0;
        return '<option value="' + esc(t.trace_id) + '">' + esc(shortId(t.trace_id)) + "  "
          + esc(t.root_name) + "  " + ms(t.duration_ms) + (failed ? "  [error]" : "") + "</option>";
      }).join("");
      select.addEventListener("change", function () { showTrace(select.value); });
      if (traces.length) showTrace(traces[0].trace_id);
    }

    if (state.engine === "python") {
      pyJson("store.query_traces(limit=60)").then(fill).catch(function () {
        loadPrecomputed().then(function (pre) { fill(pre.traces || []); });
      });
    } else {
      loadPrecomputed().then(function (pre) { fill(pre.traces || []); });
    }
  }

  function showTrace(traceId) {
    var target = $("tr-waterfall");
    busy(target, "loading spans...");

    var work = state.engine === "python"
      ? pyJson("store.get_trace_spans(" + JSON.stringify(traceId) + ")")
      : loadPrecomputed().then(function (pre) {
          var hit = (pre.traces || []).filter(function (t) { return t.trace_id === traceId; })[0];
          return hit ? hit.spans : [];
        });

    work.then(function (spans) {
      if (!spans || !spans.length) {
        target.innerHTML = '<div class="empty">No spans for this trace.</div>';
        return;
      }
      var start = Math.min.apply(null, spans.map(function (s) { return Number(s.start_time); }));
      var end = Math.max.apply(null, spans.map(function (s) {
        return Number(s.end_time || s.start_time);
      }));
      var span = Math.max(end - start, 0.000001);

      $("tr-meta").textContent = spans.length + " spans, " + ms((end - start) * 1000) + " total";

      target.innerHTML = "<div class='panel'><div class='panel-b'>" + spans.map(function (s) {
        var offset = ((Number(s.start_time) - start) / span) * 100;
        var width = (((Number(s.end_time || s.start_time) - Number(s.start_time))) / span) * 100;
        var failed = s.status === "error";
        return "<div class='wf-row' data-span='" + esc(s.span_id) + "'>"
          + "<div class='wf-name'>" + (s.parent_span_id ? "&nbsp;&nbsp;" : "")
          + "<span class='pill" + (failed ? " error" : "") + "'>" + esc(s.kind) + "</span> "
          + esc(s.name) + "</div>"
          + "<div class='wf-track'><div class='wf-bar" + (failed ? " error" : "")
          + "' style='left:" + offset + "%;width:" + Math.max(width, 0.6) + "%'></div></div>"
          + "<div class='wf-ms'>" + ms(s.duration_ms) + "</div></div>";
      }).join("") + "</div></div>";

      target.querySelectorAll(".wf-row").forEach(function (row) {
        row.addEventListener("click", function () {
          var hit = spans.filter(function (s) { return String(s.span_id) === row.dataset.span; })[0];
          showSpanDetail(hit);
        });
      });
      showSpanDetail(spans[0]);
    }).catch(function (error) {
      target.innerHTML = '<div class="explain bad">' + esc(error.message) + "</div>";
    });
  }

  function showSpanDetail(span) {
    if (!span) return;
    var attributes = span.attributes || {};
    var rows = Object.keys(attributes).sort().map(function (key) {
      var value = attributes[key];
      if (value && typeof value === "object") value = JSON.stringify(value);
      return "<tr><td class='mono'>" + esc(key) + "</td><td class='mono'>"
        + esc(String(value).slice(0, 400)) + "</td></tr>";
    }).join("");

    $("tr-detail").innerHTML = "<div class='panel'><div class='panel-h'>"
      + esc(span.name) + " &middot; " + esc(span.kind) + " &middot; " + ms(span.duration_ms)
      + "</div><div class='panel-b'>"
      + (span.status_message
          ? "<div class='explain bad'>" + esc(span.status_message) + "</div>" : "")
      + (rows
          ? "<table class='t'><tr><th>attribute</th><th>value</th></tr>" + rows + "</table>"
          : "<div class='empty'>No attributes on this span.</div>")
      + "</div></div>";
  }

  // -- REPL --------------------------------------------------------------

  var REPL_EXAMPLES = [
    {
      label: "root cause",
      code: "report = rootcause.analyze(traces)\n"
        + "for h in report.hypotheses[:3]:\n"
        + "    print(h.dimension, '=', h.value, '| lift', round(h.lift, 2),\n"
        + "          '| covers', round(h.coverage, 2), '| p', h.p_value)",
    },
    {
      label: "TQL",
      code: "result = search(store, 'error:true cost>0.001 order:cost limit:5')\n"
        + "print(result['matched'], 'matched')\n"
        + "print(explain(parse('error:true cost>0.001 order:cost limit:5')))",
    },
    {
      label: "a typo is an error",
      code: "try:\n"
        + "    search(store, 'modle:gpt-4o')\n"
        + "except Exception as exc:\n"
        + "    print(type(exc).__name__ + ':', exc)",
    },
    {
      label: "clusters",
      code: "report = clustering.cluster_failures(spans, traces)\n"
        + "print(report['summary'])\n"
        + "for c in report['clusters'][:5]:\n"
        + "    print(f\"{c['count']:>3}  {c['trend']:<8} {c['label'][:60]}\")",
    },
    {
      label: "sessions",
      code: "report = sessions_mod.session_report(traces)\n"
        + "print('sessions      ', report['sessions'])\n"
        + "print('struggle rate ', round(report['struggle_rate'], 4))\n"
        + "print('rephrase rate ', report['rephrase_rate'], '<- None means unmeasurable')\n"
        + "for w in report['warnings']:\n"
        + "    print('warning:', w)",
    },
    {
      label: "stats kernel",
      code: "from tracemind.analysis import stats\n"
        + "a, b = [1, 2, 3, 4, 5, 6], [4, 5, 6, 7, 8, 9]\n"
        + "print('mann-whitney ', stats.mann_whitney_u(a, b))\n"
        + "print('cliffs delta ', stats.cliffs_delta(a, b))\n"
        + "print('wilson 95%   ', stats.wilson_interval(38, 600))",
    },
    {
      label: "alerts",
      code: "for alert in evaluate(store):\n"
        + "    flag = 'FIRE' if alert.triggered else ' ok '\n"
        + "    print(f'[{flag}] {alert.rule}: {alert.message}')",
    },
  ];

  function renderRepl() {
    $("repl-examples").innerHTML = REPL_EXAMPLES.map(function (ex, i) {
      return '<button class="chip" data-i="' + i + '">' + esc(ex.label) + "</button>";
    }).join("");

    $("repl-examples").addEventListener("click", function (event) {
      var chip = event.target.closest(".chip");
      if (!chip) return;
      $("repl-code").value = REPL_EXAMPLES[Number(chip.dataset.i)].code;
      runRepl();
    });

    $("repl-run").addEventListener("click", runRepl);
    $("repl-clear").addEventListener("click", function () { $("repl-out").textContent = ""; });
    $("repl-code").addEventListener("keydown", function (event) {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        runRepl();
      }
    });
    $("repl-retry").addEventListener("click", function () { window.location.reload(); });

    $("repl-code").value = REPL_EXAMPLES[0].code;
    if (state.engine === "python") runRepl();
  }

  function runRepl() {
    if (state.engine !== "python") return;
    var code = $("repl-code").value;
    var out = $("repl-out");
    out.innerHTML = '<span class="meta"><span class="spin"></span> running...</span>';
    var started = performance.now();

    var wrapped =
      "import sys, io, traceback\n" +
      "_buf = io.StringIO()\n" +
      "_old = sys.stdout\n" +
      "sys.stdout = _buf\n" +
      "try:\n" +
      indent(code) + "\n" +
      "except Exception:\n" +
      "    _buf.write(traceback.format_exc())\n" +
      "finally:\n" +
      "    sys.stdout = _old\n" +
      "_buf.getvalue()";

    py(wrapped).then(function (text) {
      var elapsed = Math.round(performance.now() - started);
      $("repl-timing").textContent = "ran in " + elapsed + " ms";
      var body = String(text || "").trim() || "(no output)";
      var isError = body.indexOf("Traceback") === 0;
      out.innerHTML = isError ? '<span class="err">' + esc(body) + "</span>" : esc(body);
    }).catch(function (error) {
      out.innerHTML = '<span class="err">' + esc(String(error)) + "</span>";
    });
  }

  function indent(code) {
    return code.split("\n").map(function (line) { return "    " + line; }).join("\n");
  }

  // -- go ----------------------------------------------------------------

  boot();
})();
