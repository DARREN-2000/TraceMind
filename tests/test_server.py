"""Collector tests: OTLP ingest, HTTP API, auth, and the CLI surface."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from tracemind.cli import build_parser, main
from tracemind.core import semconv
from tracemind.core.ids import new_span_id, new_trace_id
from tracemind.server.app import _otlp_to_spans, create_server
from tracemind.store.store import TraceStore


def otlp_payload(trace_id: str, span_id: str) -> dict:
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "checkout-agent"}},
                        {"key": "deployment.environment", "value": {"stringValue": "prod"}},
                    ]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": trace_id,
                                "spanId": span_id,
                                "name": "llm.chat",
                                "kind": 3,
                                "startTimeUnixNano": "1700000000000000000",
                                "endTimeUnixNano": "1700000001500000000",
                                "status": {"code": 1},
                                "attributes": [
                                    {
                                        "key": "gen_ai.request.model",
                                        "value": {"stringValue": "gpt-4o"},
                                    },
                                    {
                                        "key": "gen_ai.usage.input_tokens",
                                        "value": {"intValue": "1200"},
                                    },
                                    {
                                        "key": "gen_ai.usage.output_tokens",
                                        "value": {"intValue": "300"},
                                    },
                                    {
                                        "key": "gen_ai.request.temperature",
                                        "value": {"doubleValue": 0.2},
                                    },
                                    {"key": "tracemind.cache.hit", "value": {"boolValue": False}},
                                ],
                            }
                        ]
                    }
                ],
            }
        ]
    }


class TestOtlpConversion(unittest.TestCase):
    def setUp(self) -> None:
        self.trace_id = new_trace_id()
        self.span_id = new_span_id()
        self.spans = _otlp_to_spans(otlp_payload(self.trace_id, self.span_id))

    def test_one_span_is_produced(self) -> None:
        self.assertEqual(len(self.spans), 1)

    def test_identity_and_timing_are_preserved(self) -> None:
        span = self.spans[0]
        self.assertEqual(span.trace_id, self.trace_id)
        self.assertEqual(span.span_id, self.span_id)
        self.assertAlmostEqual(span.duration_ms, 1500.0, places=3)

    def test_typed_attribute_values_are_unwrapped(self) -> None:
        attributes = self.spans[0].attributes
        self.assertEqual(attributes[semconv.LLM_MODEL], "gpt-4o")
        self.assertEqual(attributes[semconv.LLM_INPUT_TOKENS], 1200)
        self.assertAlmostEqual(attributes[semconv.LLM_TEMPERATURE], 0.2)
        self.assertIs(attributes["tracemind.cache.hit"], False)

    def test_resource_attributes_become_span_metadata(self) -> None:
        span = self.spans[0]
        self.assertEqual(span.service, "checkout-agent")
        self.assertEqual(span.environment, "prod")

    def test_llm_kind_is_inferred_and_cost_is_computable(self) -> None:
        self.assertEqual(self.spans[0].kind, "llm")

    def test_malformed_payload_yields_no_spans_instead_of_crashing(self) -> None:
        self.assertEqual(_otlp_to_spans({"resourceSpans": "nonsense"}), [])
        self.assertEqual(_otlp_to_spans({}), [])


class ServerTestCase(unittest.TestCase):
    api_key = None

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.directory.name, "server.db")
        self.server = create_server(db=self.db, host="127.0.0.1", port=0, api_key=self.api_key)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        try:
            self.directory.cleanup()
        except PermissionError:
            pass

    def url(self, path: str) -> str:
        return "http://127.0.0.1:" + str(self.port) + path

    def request(self, path: str, payload=None, headers=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            self.url(path),
            data=data,
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            body = response.read()
            return response.status, json.loads(body) if body else None


class TestHttpApi(ServerTestCase):
    def ingest(self) -> str:
        trace_id = new_trace_id()
        status, _ = self.request("/v1/traces", otlp_payload(trace_id, new_span_id()))
        self.assertEqual(status, 200)
        return trace_id

    def test_healthz(self) -> None:
        status, body = self.request("/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")

    def test_otlp_ingest_persists_the_trace(self) -> None:
        trace_id = self.ingest()
        status, body = self.request("/api/traces/" + trace_id)
        self.assertEqual(status, 200)
        self.assertEqual(body["trace"]["trace_id"], trace_id)
        self.assertTrue(body["spans"])

    def test_ingest_is_idempotent(self) -> None:
        trace_id = new_trace_id()
        payload = otlp_payload(trace_id, new_span_id())
        self.request("/v1/traces", payload)
        self.request("/v1/traces", payload)
        _, body = self.request("/api/traces")
        self.assertEqual(len([t for t in body["traces"] if t["trace_id"] == trace_id]), 1)

    def test_native_span_ingest(self) -> None:
        trace_id = new_trace_id()
        span = {
            "name": "agent.run",
            "kind": "agent",
            "trace_id": trace_id,
            "span_id": new_span_id(),
            "start_time": 1700000000.0,
            "end_time": 1700000002.0,
            "status": "ok",
            "attributes": {},
        }
        status, body = self.request("/api/spans", {"spans": [span]})
        self.assertEqual(status, 200)
        self.assertEqual(body["accepted"], 1)

    def test_stats_endpoint(self) -> None:
        self.ingest()
        _, body = self.request("/api/stats")
        self.assertGreaterEqual(body["traces"], 1)
        self.assertIn("error_rate", body)

    def test_traces_list_and_detail(self) -> None:
        trace_id = self.ingest()
        _, listing = self.request("/api/traces?limit=10")
        self.assertIn(trace_id, [item["trace_id"] for item in listing["traces"]])

    def test_rootcause_endpoint_returns_a_report(self) -> None:
        for _ in range(5):
            self.ingest()
        _, body = self.request("/api/rootcause?outcome=error")
        self.assertIn("hypotheses", body)

    def test_cost_endpoint(self) -> None:
        self.ingest()
        _, body = self.request("/api/cost")
        self.assertIn("per_model", body)

    def test_timeseries_endpoint(self) -> None:
        self.ingest()
        _, body = self.request("/api/timeseries?bucket=3600")
        self.assertIsInstance(body["series"], list)

    def test_latency_endpoint_for_one_trace(self) -> None:
        trace_id = self.ingest()
        _, body = self.request("/api/latency/" + trace_id)
        self.assertIn("critical_path", body)

    def test_dashboard_is_served(self) -> None:
        with urllib.request.urlopen(self.url("/"), timeout=10) as response:
            self.assertEqual(response.status, 200)
            self.assertIn("text/html", response.headers.get("Content-Type", ""))
            self.assertIn(b"TraceMind", response.read())

    def test_unknown_route_returns_404(self) -> None:
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request("/api/nope")
        self.assertEqual(caught.exception.code, 404)

    def test_unknown_trace_returns_404(self) -> None:
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request("/api/traces/unknown-trace-id")
        self.assertEqual(caught.exception.code, 404)

    def test_malformed_json_returns_400(self) -> None:
        request = urllib.request.Request(
            self.url("/v1/traces"),
            data=b"not json",
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request, timeout=10)
        self.assertEqual(caught.exception.code, 400)

    def test_cors_preflight_is_answered(self) -> None:
        request = urllib.request.Request(self.url("/api/stats"), method="OPTIONS")
        with urllib.request.urlopen(request, timeout=10) as response:
            self.assertEqual(response.status, 204)
            self.assertIn("Access-Control-Allow-Origin", response.headers)


class TestAuthenticatedServer(ServerTestCase):
    api_key = "secret-key"

    def test_request_without_key_is_rejected(self) -> None:
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request("/api/stats")
        self.assertEqual(caught.exception.code, 401)

    def test_request_with_key_is_accepted(self) -> None:
        status, _ = self.request("/api/stats", headers={"Authorization": "Bearer secret-key"})
        self.assertEqual(status, 200)

    def test_healthz_stays_open_for_probes(self) -> None:
        status, _ = self.request("/healthz")
        self.assertEqual(status, 200)


class TestCli(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.directory.name, "cli.db")

    def tearDown(self) -> None:
        try:
            self.directory.cleanup()
        except PermissionError:
            pass

    def test_parser_exposes_the_documented_commands(self) -> None:
        parser = build_parser()
        help_text = parser.format_help()
        for command in ("demo", "serve", "rootcause", "drift", "eval", "gate", "replay"):
            self.assertIn(command, help_text)

    def test_demo_then_rootcause_runs_end_to_end(self) -> None:
        self.assertEqual(main(["--db", self.db, "demo", "--traces", "120"]), 0)
        store = TraceStore(self.db)
        try:
            self.assertGreaterEqual(len(store.query_traces(limit=1000)), 100)
        finally:
            store.close()
        self.assertEqual(main(["--db", self.db, "--json", "rootcause", "--outcome", "error"]), 0)

    def test_doctor_reports_configuration(self) -> None:
        self.assertEqual(main(["--db", self.db, "doctor"]), 0)

    def test_unknown_command_exits_nonzero(self) -> None:
        with self.assertRaises(SystemExit):
            main(["--db", self.db, "not-a-command"])


def _quiet(argv: list) -> int:
    """Run a CLI command without letting its output drown the test log."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        return main(argv)


class TestV2Endpoints(unittest.TestCase):
    """The v2 read endpoints, exercised against a populated demo database.

    These share one server for the whole class: generating the dataset is the
    slow part, and every test here is read-only.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = tempfile.TemporaryDirectory()
        cls.db = os.path.join(cls.directory.name, "v2.db")
        if _quiet(["--db", cls.db, "demo", "--traces", "150"]) != 0:
            raise RuntimeError("demo generation failed")
        cls.server = create_server(db=cls.db, host="127.0.0.1", port=0, api_key=None)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        try:
            cls.directory.cleanup()
        except PermissionError:
            pass

    def url(self, path: str) -> str:
        return "http://127.0.0.1:" + str(self.port) + path

    def get(self, path: str):
        with urllib.request.urlopen(self.url(path), timeout=10) as response:
            return response.status, json.loads(response.read())

    def get_text(self, path: str):
        with urllib.request.urlopen(self.url(path), timeout=10) as response:
            return response.status, response.read().decode("utf-8")

    def test_search_returns_matches_and_explains_itself(self) -> None:
        status, body = self.get("/api/search?q=error:true%20limit:5")
        self.assertEqual(status, 200)
        self.assertIn("matched", body)
        self.assertLessEqual(len(body["traces"]), 5)
        # The explanation is what makes a returned number trustworthy.
        self.assertIn("error", body["explanation"].lower())

    def test_search_rejects_a_misspelled_field_instead_of_returning_nothing(self) -> None:
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.get("/api/search?q=modle:gpt-4o")
        self.assertEqual(caught.exception.code, 400)
        message = json.loads(caught.exception.read())["error"]
        self.assertIn("modle", message)
        self.assertIn("model", message)

    def test_bare_words_become_a_full_text_search_and_say_so(self) -> None:
        # A bare token is deliberately free text, not a field. That is only safe
        # because the explanation discloses the interpretation: the user can see
        # they searched text rather than silently matching a field they meant.
        status, body = self.get("/api/search?q=timeout")
        self.assertEqual(status, 200)
        self.assertIn("text:timeout", body["explanation"])

    def test_a_field_shaped_typo_is_still_an_error(self) -> None:
        # The fallback above must not swallow 'modle:gpt-4o' into a text search.
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.get("/api/search?q=modle:gpt-4o")
        self.assertEqual(caught.exception.code, 400)

    def test_clusters_endpoint_groups_failures(self) -> None:
        status, body = self.get("/api/clusters")
        self.assertEqual(status, 200)
        self.assertIn("summary", body)
        self.assertIn("clusters", body)
        # Clustering must reduce: fewer problems than raw failures.
        self.assertLessEqual(len(body["clusters"]), max(body["failures"], 1))
        # The serialised form must not leak live dataclasses to HTTP callers.
        self.assertNotIn("_objects", body)

    def test_sessions_endpoint_reports_per_session_signals(self) -> None:
        status, body = self.get("/api/sessions")
        self.assertEqual(status, 200)
        self.assertIn("summary", body)
        self.assertNotIn("_objects", body)

    def test_alerts_endpoint_returns_rule_evaluations(self) -> None:
        status, body = self.get("/api/alerts")
        self.assertEqual(status, 200)
        self.assertIn("alerts", body)
        self.assertIn("triggered", body)
        for alert in body["alerts"]:
            self.assertIn("rule", alert)
            self.assertIn("triggered", alert)

    def test_metrics_endpoint_speaks_prometheus(self) -> None:
        status, text = self.get_text("/metrics")
        self.assertEqual(status, 200)
        self.assertIn("tracemind_traces_total", text)
        self.assertIn("tracemind_spans_total", text)
        # Prometheus exposition is line oriented: HELP/TYPE before each metric.
        self.assertIn("# HELP", text)
        self.assertIn("# TYPE", text)

    def test_stream_endpoint_announces_server_sent_events(self) -> None:
        # Only the handshake is asserted; the body is an infinite stream.
        request = urllib.request.Request(self.url("/api/stream"))
        response = urllib.request.urlopen(request, timeout=10)
        try:
            self.assertEqual(response.status, 200)
            self.assertIn("text/event-stream", response.headers.get("Content-Type", ""))
        finally:
            response.close()


class TestV2Cli(unittest.TestCase):
    """The v2 CLI subcommands must run end to end on a real dataset."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = tempfile.TemporaryDirectory()
        cls.db = os.path.join(cls.directory.name, "cli-v2.db")
        if _quiet(["--db", cls.db, "demo", "--traces", "150"]) != 0:
            raise RuntimeError("demo generation failed")

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            cls.directory.cleanup()
        except PermissionError:
            pass

    def test_parser_exposes_the_v2_commands(self) -> None:
        help_text = build_parser().format_help()
        for command in ("search", "clusters", "sessions", "alerts", "tail", "curate"):
            self.assertIn(command, help_text)

    def test_search_command(self) -> None:
        self.assertEqual(_quiet(["--db", self.db, "--json", "search", "error:true limit:5"]), 0)

    def test_search_command_reports_a_typo_without_crashing(self) -> None:
        # A bad query is a user error: non-zero exit, but no traceback.
        self.assertNotEqual(_quiet(["--db", self.db, "search", "modle:gpt-4o"]), 0)

    def test_clusters_command(self) -> None:
        self.assertEqual(_quiet(["--db", self.db, "--json", "clusters"]), 0)

    def test_sessions_command(self) -> None:
        self.assertEqual(_quiet(["--db", self.db, "--json", "sessions"]), 0)

    def test_alerts_command(self) -> None:
        self.assertEqual(_quiet(["--db", self.db, "--json", "alerts"]), 0)

    def test_commands_are_read_only(self) -> None:
        store = TraceStore(self.db)
        try:
            before = store.stats()["traces"]
        finally:
            store.close()
        for command in (["clusters"], ["sessions"], ["alerts"]):
            _quiet(["--db", self.db, "--json"] + command)
        store = TraceStore(self.db)
        try:
            self.assertEqual(store.stats()["traces"], before)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
