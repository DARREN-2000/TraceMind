"""Conversation-level analytics.

Trace-level metrics systematically flatter an agent product. Every individual
call can return 200 OK while the user asks the same question four times and
leaves. The unit of user value is the conversation, not the request, so this
module aggregates traces by ``session_id`` and looks for struggle:

* the session ended on an error (abandonment),
* repeated failures across turns,
* consecutive turns that are near-duplicates (rephrasing, which is the closest
  proxy for "that answer did not help" that does not require asking the user
  or paying a judge model).

These are signals, not verdicts. Each one is reported with the count that
produced it so a human can disagree with it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core.model import Status, TraceSummary
from . import stats as stats_mod

__all__ = ["SessionSummary", "session_report", "summarize_sessions"]


def _tokens(text: str) -> set:
    return {word for word in str(text).lower().split() if len(word) > 2}


def _similar(left: str, right: str) -> float:
    """Jaccard over word sets. Cheap, order-insensitive, good enough to spot a
    rephrase; deliberately not a semantic model."""
    first, second = _tokens(left), _tokens(right)
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


@dataclass
class SessionSummary:
    session_id: str
    user_id: str | None = None
    turns: int = 0
    trace_ids: list = field(default_factory=list)
    start_time: float = 0.0
    end_time: float = 0.0
    duration_s: float = 0.0
    cost_usd: float = 0.0
    total_tokens: int = 0
    errors: int = 0
    error_rate: float = 0.0
    models: list = field(default_factory=list)
    releases: list = field(default_factory=list)
    ended_in_error: bool = False
    repeated_turns: int = 0
    signals: list = field(default_factory=list)
    inputs_available: bool = True

    @property
    def struggled(self) -> bool:
        return bool(self.signals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "turns": self.turns,
            "trace_ids": self.trace_ids[:50],
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_s": round(self.duration_s, 3),
            "cost_usd": round(self.cost_usd, 6),
            "total_tokens": self.total_tokens,
            "errors": self.errors,
            "error_rate": self.error_rate,
            "models": self.models,
            "releases": self.releases,
            "ended_in_error": self.ended_in_error,
            "repeated_turns": self.repeated_turns,
            "signals": self.signals,
            "struggled": self.struggled,
            "inputs_available": self.inputs_available,
        }

    def explain(self) -> str:
        head = (
            f"{self.session_id}  {self.turns} turn(s)  {self.duration_s:.0f}s  "
            f"${self.cost_usd:.4f}  errors={self.errors}"
        )
        if not self.signals:
            return head
        return head + "\n    signals: " + "; ".join(self.signals)


def summarize_sessions(
    traces: Sequence[TraceSummary],
    *,
    repeat_threshold: float = 0.6,
    min_turns: int = 1,
) -> list:
    """Group traces into sessions and score each one for struggle."""
    grouped: dict[str, list] = {}
    for trace in traces:
        session_id = getattr(trace, "session_id", None)
        if not session_id:
            continue
        grouped.setdefault(session_id, []).append(trace)

    sessions: list = []
    for session_id, items in grouped.items():
        if len(items) < min_turns:
            continue
        items.sort(key=lambda trace: trace.start_time)

        session = SessionSummary(
            session_id=session_id,
            user_id=next((trace.user_id for trace in items if trace.user_id), None),
            turns=len(items),
            trace_ids=[trace.trace_id for trace in items],
            start_time=items[0].start_time,
            end_time=max(trace.end_time or trace.start_time for trace in items),
        )
        session.duration_s = max(0.0, session.end_time - session.start_time)
        session.cost_usd = sum(trace.cost_usd for trace in items)
        session.total_tokens = sum(trace.total_tokens for trace in items)
        session.errors = sum(1 for trace in items if trace.status == Status.ERROR)
        session.error_rate = session.errors / len(items)
        session.ended_in_error = items[-1].status == Status.ERROR
        session.models = sorted({model for trace in items for model in trace.models})
        session.releases = sorted({trace.release for trace in items if trace.release})

        # Rephrasing requires the real user input. An earlier version fell back
        # to root_name when no input was captured, which made every session in
        # a single-entrypoint service look like a rephrase - a 54% "struggle"
        # rate that was pure measurement artifact. A signal you cannot measure
        # must report "unknown", not "yes".
        for previous, current in zip(items, items[1:]):
            first = previous.dimensions.get("tracemind.input")
            second = current.dimensions.get("tracemind.input")
            if not first or not second:
                session.inputs_available = False
                continue
            if _similar(str(first), str(second)) >= repeat_threshold:
                session.repeated_turns += 1

        if session.ended_in_error:
            session.signals.append("abandoned on an error")
        if session.turns >= 3 and session.errors >= 2:
            session.signals.append(f"{session.errors} failures across {session.turns} turns")
        if session.repeated_turns >= 2:
            session.signals.append(f"{session.repeated_turns} rephrased turns")
        sessions.append(session)

    sessions.sort(key=lambda item: item.start_time, reverse=True)
    return sessions


def session_report(
    traces: Sequence[TraceSummary], *, top: int = 10, **kwargs: Any
) -> dict[str, Any]:
    """Fleet-level conversation health."""
    sessions = summarize_sessions(traces, **kwargs)
    orphans = sum(1 for trace in traces if not trace.session_id)

    if not sessions:
        return {
            "sessions": 0,
            "traces_without_session": orphans,
            "worst": [],
            "warnings": [
                "no traces carry a session id - set session_id on your root span "
                "to unlock conversation-level analysis"
            ],
            "summary": "no sessions found",
            "_objects": [],
        }

    turns = [float(session.turns) for session in sessions]
    costs = [session.cost_usd for session in sessions]
    multi_turn = [session for session in sessions if session.turns > 1]
    struggling = [session for session in sessions if session.struggled]
    measurable = [session for session in sessions if session.inputs_available]

    worst = sorted(
        sessions,
        key=lambda item: (len(item.signals), item.errors, item.cost_usd),
        reverse=True,
    )[:top]

    warnings: list = []
    if orphans:
        warnings.append(f"{orphans} trace(s) have no session id and are excluded from this view")
    if len(sessions) < 20:
        warnings.append(
            f"only {len(sessions)} session(s); treat these rates as anecdotes, not metrics"
        )
    blind = sum(1 for session in sessions if not session.inputs_available)
    if blind:
        warnings.append(
            f"{blind} multi-turn session(s) had no captured input, so rephrasing could "
            "not be measured there - set tracemind.input on the root span to enable it"
        )

    return {
        "sessions": len(sessions),
        "traces_without_session": orphans,
        "mean_turns": stats_mod.mean(turns),
        "p95_turns": stats_mod.percentile(turns, 95),
        "multi_turn_share": len(multi_turn) / len(sessions),
        "struggle_rate": len(struggling) / len(sessions),
        "abandon_rate": sum(1 for s in sessions if s.ended_in_error) / len(sessions),
        "rephrase_rate": (
            sum(1 for s in measurable if s.repeated_turns) / len(measurable) if measurable else None
        ),
        "rephrase_measurable_sessions": len(measurable),
        "cost_per_session": stats_mod.mean(costs),
        "p95_cost_per_session": stats_mod.percentile(costs, 95),
        "total_cost_usd": sum(costs),
        "worst": [session.to_dict() for session in worst],
        "warnings": warnings,
        "summary": (
            f"{len(sessions)} sessions, {stats_mod.mean(turns):.1f} turns on average; "
            f"{len(struggling)} ({len(struggling) / len(sessions):.0%}) show a struggle signal"
        ),
        "_objects": sessions,
    }
