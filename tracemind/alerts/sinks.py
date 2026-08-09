"""Alert delivery.

Three rules govern this file:

1. **A sink never raises.** A broken webhook must not take down the collector
   or abort an evaluation run. Delivery failures are captured and reported in
   the result payload instead of propagating.
2. **Cooldowns are persisted, not in-memory.** Alerting is usually run from
   cron or CI, so the process exits between evaluations. In-process cooldown
   state would mean every run re-notifies. State lives in the store's ``meta``
   table under ``alerts.last_fired``.
3. **No SDKs.** Slack and Teams both accept a plain JSON POST, so
   ``urllib.request`` covers them. Adding two dependencies to format a
   dictionary is not a trade worth making.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

__all__ = [
    "ConsoleSink",
    "FileSink",
    "Sink",
    "WebhookSink",
    "deliver",
    "sink_from_uri",
]

_STATE_KEY = "alerts.last_fired"


class Sink:
    """Base sink. Subclasses implement :meth:`send`."""

    name = "sink"

    def send(self, alert: Any) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class ConsoleSink(Sink):
    name = "console"

    def __init__(self, stream: Any = None) -> None:
        self._stream = stream or sys.stdout

    def send(self, alert: Any) -> None:
        self._stream.write(alert.explain() + "\n")
        self._stream.flush()


class FileSink(Sink):
    """Append alerts as JSON lines. Useful for CI artifacts and for tests."""

    name = "file"

    def __init__(self, path: str) -> None:
        self.path = path

    def send(self, alert: Any) -> None:
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(alert.to_dict(), default=str) + "\n")


class WebhookSink(Sink):
    """POST to Slack, Teams, or any JSON endpoint.

    The payload shape is inferred from the URL so the common cases need no
    configuration, and ``format="json"`` sends the raw alert for anything else.
    """

    name = "webhook"

    def __init__(
        self,
        url: str,
        *,
        format: str | None = None,
        timeout: float = 10.0,
        headers: dict | None = None,
    ) -> None:
        self.url = url
        self.timeout = timeout
        self.headers = dict(headers or {})
        if format:
            self.format = format
        elif "slack.com" in url:
            self.format = "slack"
        elif "office.com" in url or "outlook" in url:
            self.format = "teams"
        else:
            self.format = "json"

    def _payload(self, alert: Any) -> dict:
        if self.format == "slack":
            emoji = {"critical": ":rotating_light:", "warning": ":warning:"}.get(
                alert.severity, ":information_source:"
            )
            return {
                "text": f"{emoji} *{alert.rule}*\n```{alert.explain()}```",
            }
        if self.format == "teams":
            return {
                "@type": "MessageCard",
                "@context": "http://schema.org/extensions",
                "themeColor": {"critical": "f85149", "warning": "d29922"}.get(
                    alert.severity, "4c8dff"
                ),
                "title": f"TraceMind: {alert.rule}",
                "text": alert.explain().replace("\n", "\n\n"),
            }
        return alert.to_dict()

    def send(self, alert: Any) -> None:
        body = json.dumps(self._payload(alert), default=str).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json", **self.headers},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            response.read()


def sink_from_uri(uri: str) -> Sink:
    """Build a sink from a CLI-friendly string.

    ``-`` or ``console`` -> stdout, ``file:/path`` -> JSONL, ``http(s)://`` ->
    webhook.
    """
    if uri in ("-", "console", "stdout"):
        return ConsoleSink()
    if uri.startswith("file:"):
        return FileSink(uri[len("file:") :])
    if uri.startswith("http://") or uri.startswith("https://"):
        return WebhookSink(uri)
    raise ValueError(
        f"unsupported sink {uri!r}; use '-', 'file:/path/alerts.jsonl', or an https URL"
    )


def _load_state(store: Any) -> dict:
    try:
        row = store.conn.execute("SELECT value FROM meta WHERE key = ?", (_STATE_KEY,)).fetchone()
    except Exception:
        return {}
    if not row:
        return {}
    try:
        return json.loads(row[0])
    except (TypeError, ValueError):
        return {}


def _save_state(store: Any, state: dict) -> None:
    try:
        with store.conn:
            store.conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (_STATE_KEY, json.dumps(state)),
            )
    except Exception:
        # Losing cooldown state means an extra notification, which is strictly
        # better than losing the alert.
        pass


def deliver(
    store: Any,
    alerts: Sequence[Any],
    sinks: Sequence[Sink],
    *,
    force: bool = False,
    now: float | None = None,
    cooldowns: dict | None = None,
) -> dict[str, Any]:
    """Send triggered alerts, honouring per-rule cooldowns.

    Returns a report rather than printing, so the CLI, the server and tests can
    each present it their own way.
    """
    now = time.time() if now is None else now
    state = _load_state(store)
    cooldowns = cooldowns or {}

    sent = 0
    suppressed: list = []
    failures: list = []
    triggered = [alert for alert in alerts if alert.triggered]

    for alert in triggered:
        cooldown = cooldowns.get(alert.rule, 0.0)
        last = state.get(alert.rule)
        if not force and last is not None and cooldown and (now - float(last)) < cooldown:
            remaining = int(cooldown - (now - float(last)))
            suppressed.append({"rule": alert.rule, "reason": f"cooldown, {remaining}s remaining"})
            continue

        delivered_any = False
        for sink in sinks:
            try:
                sink.send(alert)
                delivered_any = True
            except Exception as exc:
                failures.append(
                    {"rule": alert.rule, "sink": sink.name, "error": f"{type(exc).__name__}: {exc}"}
                )
        if delivered_any:
            sent += 1
            state[alert.rule] = now

    _save_state(store, state)

    return {
        "evaluated": len(alerts),
        "triggered": len(triggered),
        "sent": sent,
        "suppressed": suppressed,
        "failures": failures,
    }
