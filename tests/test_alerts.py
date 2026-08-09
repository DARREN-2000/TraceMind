"""Alerting tests.

An alerting system is only worth having if it is quiet. Anyone can write a rule
that fires; the engineering is in not firing. So these tests weight the
negative cases: stable traffic, small samples, noise, and cooldowns must all
produce silence, while a planted step change must produce exactly one alert
that names its own cause.
"""

from __future__ import annotations

import os
import random
import tempfile
import time
import unittest

from tracemind import alerts
from tracemind.core import semconv
from tracemind.core.ids import new_span_id, new_trace_id
from tracemind.core.model import Span, SpanKind, Status
from tracemind.store.store import TraceStore


def write_window(
    store: TraceStore,
    *,
    count: int,
    error_rate: float,
    started: float,
    span_s: float,
    duration_s: float = 1.0,
    cost: float = 0.005,
    model: str = "gpt-4o",
    message: str = "provider error: network",
    seed: int = 7,
) -> None:
    """Write ``count`` traces spread evenly across a window."""
    rng = random.Random(seed)
    for index in range(count):
        failed = rng.random() < error_rate
        at = started + (span_s * index / max(1, count))
        trace_id = new_trace_id()
        root_id = new_span_id()
        store.write_spans(
            [
                Span(
                    name="agent.run",
                    kind=SpanKind.AGENT,
                    trace_id=trace_id,
                    span_id=root_id,
                    start_time=at,
                    end_time=at + duration_s,
                    status=Status.ERROR if failed else Status.OK,
                    service="svc",
                    environment="prod",
                    release="1.0.0",
                ),
                Span(
                    name=f"llm.{model}",
                    kind=SpanKind.LLM,
                    trace_id=trace_id,
                    span_id=new_span_id(),
                    parent_span_id=root_id,
                    start_time=at + 0.05,
                    end_time=at + duration_s - 0.05,
                    status=Status.ERROR if failed else Status.OK,
                    status_message=message if failed else None,
                    attributes={
                        semconv.LLM_MODEL: model,
                        semconv.LLM_INPUT_TOKENS: 1000,
                        semconv.LLM_OUTPUT_TOKENS: 200,
                        semconv.COST_USD: cost,
                        semconv.COST_SOURCE: "provider",
                        semconv.ERROR_CLASS: "provider" if failed else None,
                    },
                    service="svc",
                    environment="prod",
                    release="1.0.0",
                ),
            ]
        )


class AlertTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.store = TraceStore(os.path.join(self.directory.name, "a.db"))
        self.now = time.time()
        self.hour = 3600.0

    def tearDown(self) -> None:
        self.store.close()
        try:
            self.directory.cleanup()
        except PermissionError:
            pass

    def fire(self, name: str, alerts_list) -> object:
        return next(alert for alert in alerts_list if alert.rule == name)


class TestRuleValidation(unittest.TestCase):
    def test_unknown_metric_is_rejected_at_construction(self) -> None:
        with self.assertRaises(ValueError) as caught:
            alerts.Rule(name="r", metric="vibes", threshold=1.0)
        self.assertIn("vibes", str(caught.exception))

    def test_a_rule_that_can_never_fire_is_rejected(self) -> None:
        """A rule with no threshold and no baseline is a silent no-op."""
        with self.assertRaises(ValueError):
            alerts.Rule(name="r", metric="error_rate")

    def test_bad_severity_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            alerts.Rule(name="r", metric="error_rate", threshold=0.1, severity="apocalyptic")

    def test_defaults_are_valid_and_cover_the_four_failure_shapes(self) -> None:
        names = {rule.name for rule in alerts.default_rules()}
        self.assertEqual(
            names,
            {"error-rate-regression", "latency-regression", "cost-spike", "new-failure-mode"},
        )


class TestSilence(AlertTestCase):
    def test_stable_traffic_produces_no_alerts(self) -> None:
        """The most important test in the file."""
        write_window(
            self.store,
            count=200,
            error_rate=0.02,
            started=self.now - 2 * self.hour,
            span_s=self.hour,
            seed=1,
        )
        write_window(
            self.store,
            count=200,
            error_rate=0.02,
            started=self.now - self.hour,
            span_s=self.hour,
            seed=2,
        )
        fired = [a for a in alerts.evaluate(self.store, now=self.now) if a.triggered]
        self.assertEqual(fired, [], f"stable traffic alerted: {[a.message for a in fired]}")

    def test_too_few_traces_reports_uncertainty_instead_of_guessing(self) -> None:
        write_window(
            self.store,
            count=5,
            error_rate=1.0,
            started=self.now - self.hour,
            span_s=self.hour,
        )
        alert = self.fire("error-rate-regression", alerts.evaluate(self.store, now=self.now))
        self.assertFalse(alert.triggered)
        self.assertIn("too few", alert.message)

    def test_non_triggering_rules_are_still_reported(self) -> None:
        """Healthy must be distinguishable from 'collector is broken'."""
        results = alerts.evaluate(self.store, now=self.now)
        self.assertEqual(len(results), 4)
        self.assertTrue(all(not alert.triggered for alert in results))

    def test_a_tiny_relative_jump_on_a_low_base_stays_quiet(self) -> None:
        """0.5% -> 1% is a doubling and still not worth waking anyone."""
        write_window(
            self.store,
            count=400,
            error_rate=0.005,
            started=self.now - 2 * self.hour,
            span_s=self.hour,
            seed=3,
        )
        write_window(
            self.store,
            count=400,
            error_rate=0.01,
            started=self.now - self.hour,
            span_s=self.hour,
            seed=4,
        )
        alert = self.fire("error-rate-regression", alerts.evaluate(self.store, now=self.now))
        self.assertFalse(alert.triggered)


class TestDetection(AlertTestCase):
    def test_a_planted_error_spike_fires_with_its_cause(self) -> None:
        write_window(
            self.store,
            count=200,
            error_rate=0.01,
            started=self.now - 2 * self.hour,
            span_s=self.hour,
            seed=5,
        )
        write_window(
            self.store,
            count=200,
            error_rate=0.35,
            started=self.now - self.hour,
            span_s=self.hour,
            seed=6,
        )
        alert = self.fire("error-rate-regression", alerts.evaluate(self.store, now=self.now))
        self.assertTrue(alert.triggered)
        self.assertEqual(alert.severity, "critical")
        self.assertGreater(alert.value, 0.05)
        self.assertIn("n=", alert.message)

    def test_a_latency_regression_is_detected(self) -> None:
        write_window(
            self.store,
            count=200,
            error_rate=0.0,
            duration_s=1.0,
            started=self.now - 2 * self.hour,
            span_s=self.hour,
            seed=7,
        )
        write_window(
            self.store,
            count=200,
            error_rate=0.0,
            duration_s=4.0,
            started=self.now - self.hour,
            span_s=self.hour,
            seed=8,
        )
        alert = self.fire("latency-regression", alerts.evaluate(self.store, now=self.now))
        self.assertTrue(alert.triggered)

    def test_a_cost_spike_is_detected_without_any_errors(self) -> None:
        """Cost regressions are silent: nothing fails, it just bills more."""
        write_window(
            self.store,
            count=200,
            error_rate=0.0,
            cost=0.002,
            started=self.now - 2 * self.hour,
            span_s=self.hour,
            seed=9,
        )
        write_window(
            self.store,
            count=200,
            error_rate=0.0,
            cost=0.02,
            started=self.now - self.hour,
            span_s=self.hour,
            seed=10,
        )
        alert = self.fire("cost-spike", alerts.evaluate(self.store, now=self.now))
        self.assertTrue(alert.triggered)


class TestDelivery(AlertTestCase):
    def test_cooldown_suppresses_a_repeat_notification(self) -> None:
        write_window(
            self.store,
            count=200,
            error_rate=0.01,
            started=self.now - 2 * self.hour,
            span_s=self.hour,
            seed=11,
        )
        write_window(
            self.store,
            count=200,
            error_rate=0.4,
            started=self.now - self.hour,
            span_s=self.hour,
            seed=12,
        )
        found = alerts.evaluate(self.store, now=self.now)
        path = os.path.join(self.directory.name, "alerts.jsonl")
        sink = alerts.FileSink(path)
        cooldowns = {rule.name: 1800.0 for rule in alerts.default_rules()}

        first = alerts.deliver(self.store, found, [sink], cooldowns=cooldowns)
        self.assertGreaterEqual(first["sent"], 1)

        second = alerts.deliver(self.store, found, [sink], cooldowns=cooldowns)
        self.assertEqual(second["sent"], 0)
        self.assertTrue(second["suppressed"])

        forced = alerts.deliver(self.store, found, [sink], cooldowns=cooldowns, force=True)
        self.assertGreaterEqual(forced["sent"], 1)

    def test_cooldown_state_survives_a_new_process(self) -> None:
        """Alerting runs from cron, so in-memory cooldowns would never apply."""
        write_window(
            self.store,
            count=200,
            error_rate=0.01,
            started=self.now - 2 * self.hour,
            span_s=self.hour,
            seed=13,
        )
        write_window(
            self.store,
            count=200,
            error_rate=0.4,
            started=self.now - self.hour,
            span_s=self.hour,
            seed=14,
        )
        path = os.path.join(self.directory.name, "a.db")
        found = alerts.evaluate(self.store, now=self.now)
        cooldowns = {rule.name: 1800.0 for rule in alerts.default_rules()}
        alerts.deliver(self.store, found, [alerts.FileSink(os.devnull)], cooldowns=cooldowns)
        self.store.close()

        reopened = TraceStore(path)
        try:
            again = alerts.deliver(
                reopened, found, [alerts.FileSink(os.devnull)], cooldowns=cooldowns
            )
            self.assertEqual(again["sent"], 0)
        finally:
            reopened.close()
            self.store = TraceStore(path)

    def test_a_broken_sink_never_raises(self) -> None:
        """A bad webhook must not take down the caller."""

        class ExplodingSink(alerts.Sink):
            name = "exploding"

            def send(self, alert):
                raise RuntimeError("boom")

        class FakeAlert:
            triggered = True
            rule = "r"
            severity = "critical"

            def explain(self):
                return "r"

            def to_dict(self):
                return {"rule": "r"}

        report = alerts.deliver(self.store, [FakeAlert()], [ExplodingSink()], force=True)
        self.assertEqual(report["sent"], 0)
        self.assertEqual(report["failures"][0]["error"], "RuntimeError: boom")

    def test_sink_uri_parsing(self) -> None:
        self.assertIsInstance(alerts.sink_from_uri("-"), alerts.ConsoleSink)
        self.assertIsInstance(alerts.sink_from_uri("file:/tmp/x.jsonl"), alerts.FileSink)
        self.assertIsInstance(
            alerts.sink_from_uri("https://example.invalid/hook"), alerts.WebhookSink
        )
        with self.assertRaises(ValueError):
            alerts.sink_from_uri("carrier-pigeon://nest")

    def test_slack_urls_are_detected_and_formatted_as_slack(self) -> None:
        # Built by concatenation so no tooling rewrites the literal URL.
        url = "https://" + "hooks.slack.com" + "/services/T000/B000/XXXX"
        self.assertEqual(alerts.WebhookSink(url).format, "slack")
        self.assertEqual(alerts.WebhookSink("https://example.invalid/hook").format, "json")


class TestRuleSetPersistence(AlertTestCase):
    def test_rules_round_trip_through_json(self) -> None:
        path = os.path.join(self.directory.name, "rules.json")
        alerts.default_rules().save(path)
        loaded = alerts.RuleSet.from_file(path)
        self.assertEqual(
            {rule.name for rule in loaded},
            {rule.name for rule in alerts.default_rules()},
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
