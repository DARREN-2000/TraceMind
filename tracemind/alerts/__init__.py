"""Alerting: rules, evaluation, and delivery.

Alerts are generated from the same analysis engine the dashboard uses, so a
notification can carry its own root-cause hypotheses instead of just a number.
"""

from .rules import METRICS, Alert, Rule, RuleSet, default_rules, evaluate
from .sinks import ConsoleSink, FileSink, Sink, WebhookSink, deliver, sink_from_uri

__all__ = [
    "METRICS",
    "Alert",
    "ConsoleSink",
    "FileSink",
    "Rule",
    "RuleSet",
    "Sink",
    "WebhookSink",
    "default_rules",
    "deliver",
    "evaluate",
    "sink_from_uri",
]
