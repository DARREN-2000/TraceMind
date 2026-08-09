"""Scorers.

A scorer maps ``(output, case)`` to a :class:`~tracemind.core.model.EvalResult`.
That is the whole contract — no base class required, no registry decorator
mandatory, no framework.

The built-ins are deliberately deterministic. LLM-as-judge is supported through
:class:`LLMJudge`, but it takes a *user-supplied* callable: TraceMind never
makes a network call on its own, which keeps the test suite hermetic, the CI
gate free, and the security review short.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..core.model import EvalResult

ScorerFn = Callable[[Any, dict[str, Any]], EvalResult]

REGISTRY: dict[str, ScorerFn] = {}


def register(name: str) -> Callable[[ScorerFn], ScorerFn]:
    def decorate(fn: ScorerFn) -> ScorerFn:
        REGISTRY[name] = fn
        return fn

    return decorate


def _result(
    scorer: str,
    score: float,
    case: dict[str, Any],
    explanation: str = "",
    threshold: float = 0.5,
    **metadata: Any,
) -> EvalResult:
    score = float(max(0.0, min(1.0, score)))
    return EvalResult(
        scorer=scorer,
        score=score,
        passed=score >= threshold,
        case_id=str(case.get("id") or case.get("case_id") or ""),
        explanation=explanation,
        metadata=metadata,
    )


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, sort_keys=True)
    except Exception:
        return str(value)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


@register("exact_match")
def exact_match(output: Any, case: dict[str, Any]) -> EvalResult:
    """Whitespace- and case-normalized equality against ``case['expected']``."""
    expected = _normalize(_text(case.get("expected")))
    actual = _normalize(_text(output))
    hit = expected == actual
    return _result(
        "exact_match",
        1.0 if hit else 0.0,
        case,
        "" if hit else f"expected {expected!r}, got {actual!r}",
    )


@register("contains")
def contains(output: Any, case: dict[str, Any]) -> EvalResult:
    """Fraction of ``case['must_contain']`` phrases present in the output."""
    needles = case.get("must_contain") or []
    if isinstance(needles, str):
        needles = [needles]
    if not needles:
        return _result("contains", 1.0, case, "no expectations declared")
    haystack = _normalize(_text(output))
    hits = [needle for needle in needles if _normalize(str(needle)) in haystack]
    missing = [needle for needle in needles if needle not in hits]
    return _result(
        "contains",
        len(hits) / len(needles),
        case,
        "" if not missing else f"missing: {missing}",
        missing=missing,
    )


@register("not_contains")
def not_contains(output: Any, case: dict[str, Any]) -> EvalResult:
    """Guardrail scorer: forbidden phrases must be absent."""
    forbidden = case.get("must_not_contain") or []
    if isinstance(forbidden, str):
        forbidden = [forbidden]
    haystack = _normalize(_text(output))
    violations = [item for item in forbidden if _normalize(str(item)) in haystack]
    return _result(
        "not_contains",
        0.0 if violations else 1.0,
        case,
        "" if not violations else f"forbidden content present: {violations}",
        violations=violations,
    )


@register("regex")
def regex(output: Any, case: dict[str, Any]) -> EvalResult:
    pattern = case.get("pattern")
    if not pattern:
        return _result("regex", 1.0, case, "no pattern declared")
    matched = re.search(str(pattern), _text(output), re.MULTILINE | re.DOTALL)
    return _result(
        "regex",
        1.0 if matched else 0.0,
        case,
        "" if matched else f"pattern {pattern!r} did not match",
    )


@register("json_valid")
def json_valid(output: Any, case: dict[str, Any]) -> EvalResult:
    """Structured-output check: parses, and satisfies a shallow schema.

    Structured-output failures are the single most common production LLM bug,
    and they are cheap to detect deterministically, so this ships in the box.
    """
    raw = output if not isinstance(output, str) else None
    if raw is None:
        text = _text(output).strip()
        fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if fenced:
            text = fenced.group(1).strip()
        try:
            raw = json.loads(text)
        except Exception as exc:
            return _result("json_valid", 0.0, case, f"invalid JSON: {exc}")

    schema = case.get("schema") or {}
    required: Sequence[str] = schema.get("required", []) if isinstance(schema, dict) else []
    if not required:
        return _result("json_valid", 1.0, case, "parsed successfully")
    if not isinstance(raw, dict):
        return _result("json_valid", 0.0, case, "expected a JSON object")
    present = [key for key in required if key in raw]
    missing = [key for key in required if key not in raw]
    types = schema.get("types", {}) if isinstance(schema, dict) else {}
    type_map = {
        "string": str,
        "number": (int, float),
        "boolean": bool,
        "array": list,
        "object": dict,
    }
    bad_types = [
        key
        for key, expected_type in types.items()
        if key in raw
        and expected_type in type_map
        and not isinstance(raw[key], type_map[expected_type])
    ]
    score = len(present) / len(required)
    if bad_types:
        score *= 0.5
    return _result(
        "json_valid",
        score,
        case,
        "" if not (missing or bad_types) else f"missing={missing} bad_types={bad_types}",
        missing=missing,
        bad_types=bad_types,
    )


@register("numeric_tolerance")
def numeric_tolerance(output: Any, case: dict[str, Any]) -> EvalResult:
    expected = case.get("expected")
    tolerance = float(case.get("tolerance", 0.01))
    numbers = re.findall(r"-?\d+(?:\.\d+)?", _text(output))
    if expected is None or not numbers:
        return _result("numeric_tolerance", 0.0, case, "no number found in output")
    try:
        target = float(expected)
    except (TypeError, ValueError):
        return _result("numeric_tolerance", 0.0, case, "expected value is not numeric")
    candidates = [float(number) for number in numbers]
    best = min(candidates, key=lambda value: abs(value - target))
    error = abs(best - target)
    scale = max(abs(target), 1e-9)
    ok = error <= tolerance * scale
    return _result(
        "numeric_tolerance",
        1.0 if ok else 0.0,
        case,
        "" if ok else f"expected {target} ±{tolerance:.1%}, closest value was {best}",
        closest=best,
        error=error,
    )


@register("token_f1")
def token_f1(output: Any, case: dict[str, Any]) -> EvalResult:
    """Bag-of-words F1 against the reference — the classic QA overlap metric.

    Crude but useful: it tolerates paraphrase while still punishing omissions,
    and unlike an LLM judge it costs nothing and never drifts.
    """
    reference = _normalize(_text(case.get("expected"))).split()
    prediction = _normalize(_text(output)).split()
    if not reference:
        return _result("token_f1", 1.0, case, "no reference")
    if not prediction:
        return _result("token_f1", 0.0, case, "empty output")
    common: dict[str, int] = {}
    reference_counts: dict[str, int] = {}
    for token in reference:
        reference_counts[token] = reference_counts.get(token, 0) + 1
    for token in prediction:
        if reference_counts.get(token, 0) > 0:
            reference_counts[token] -= 1
            common[token] = common.get(token, 0) + 1
    overlap = sum(common.values())
    if overlap == 0:
        return _result("token_f1", 0.0, case, "no token overlap")
    precision = overlap / len(prediction)
    recall = overlap / len(reference)
    f1 = 2 * precision * recall / (precision + recall)
    return _result(
        "token_f1",
        f1,
        case,
        f"P={precision:.2f} R={recall:.2f}",
        threshold=float(case.get("threshold", 0.6)),
    )


@register("latency_budget")
def latency_budget(output: Any, case: dict[str, Any]) -> EvalResult:
    """Non-functional requirement as a first-class test."""
    budget = float(case.get("latency_budget_ms", 0) or 0)
    actual = float((case.get("_observed") or {}).get("duration_ms", 0.0))
    if budget <= 0:
        return _result("latency_budget", 1.0, case, "no budget declared")
    ok = actual <= budget
    return _result(
        "latency_budget",
        1.0 if ok else 0.0,
        case,
        f"{actual:.0f}ms vs {budget:.0f}ms budget",
        observed_ms=actual,
        budget_ms=budget,
    )


@register("cost_budget")
def cost_budget(output: Any, case: dict[str, Any]) -> EvalResult:
    budget = float(case.get("cost_budget_usd", 0) or 0)
    actual = float((case.get("_observed") or {}).get("cost_usd", 0.0))
    if budget <= 0:
        return _result("cost_budget", 1.0, case, "no budget declared")
    ok = actual <= budget
    return _result(
        "cost_budget",
        1.0 if ok else 0.0,
        case,
        f"${actual:.5f} vs ${budget:.5f} budget",
        observed_usd=actual,
        budget_usd=budget,
    )


@register("no_error")
def no_error(output: Any, case: dict[str, Any]) -> EvalResult:
    observed = case.get("_observed") or {}
    failed = bool(observed.get("error"))
    return _result(
        "no_error",
        0.0 if failed else 1.0,
        case,
        str(observed.get("error") or ""),
    )


@dataclass
class LLMJudge:
    """Model-graded scorer with a caller-supplied completion function.

    ``complete`` receives a prompt and returns text. TraceMind parses a
    ``SCORE: <0-1>`` line. Self-consistency (``samples > 1``) is supported
    because a single judge sample has a standard deviation large enough to
    flip CI gates, which is a great way to teach a team to ignore the gate.
    """

    complete: Callable[[str], str]
    criteria: str = "Is the answer correct, complete and grounded in the question?"
    name: str = "llm_judge"
    threshold: float = 0.7
    samples: int = 1

    PROMPT = (
        "You are a strict evaluator. Score the RESPONSE against the CRITERIA.\n"
        "Answer with a single line 'SCORE: x' where x is between 0.0 and 1.0, "
        "then one short line 'WHY: ...'.\n\n"
        "CRITERIA: {criteria}\n\nQUESTION:\n{question}\n\n"
        "REFERENCE (may be empty):\n{reference}\n\nRESPONSE:\n{response}\n"
    )

    def __call__(self, output: Any, case: dict[str, Any]) -> EvalResult:
        prompt = self.PROMPT.format(
            criteria=case.get("criteria") or self.criteria,
            question=_text(case.get("input")),
            reference=_text(case.get("expected")),
            response=_text(output),
        )
        scores: list[float] = []
        why = ""
        for _ in range(max(1, self.samples)):
            try:
                raw = self.complete(prompt)
            except Exception as exc:
                return _result(
                    self.name,
                    0.0,
                    case,
                    f"judge call failed: {exc}",
                    threshold=self.threshold,
                    judge_error=True,
                )
            match = re.search(r"SCORE:\s*([01](?:\.\d+)?)", raw)
            if match:
                scores.append(float(match.group(1)))
            why_match = re.search(r"WHY:\s*(.+)", raw)
            if why_match:
                why = why_match.group(1).strip()[:300]
        if not scores:
            return _result(
                self.name,
                0.0,
                case,
                "judge returned no parsable score",
                threshold=self.threshold,
                judge_error=True,
            )
        mean_score = sum(scores) / len(scores)
        spread = max(scores) - min(scores)
        if spread > 0.3:
            why = f"[unstable judge, spread={spread:.2f}] {why}"
        return _result(
            self.name,
            mean_score,
            case,
            why,
            threshold=self.threshold,
            samples=scores,
            spread=spread,
        )


def get(name: str) -> ScorerFn:
    if name not in REGISTRY:
        raise KeyError(f"unknown scorer {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name]


def available() -> list[str]:
    return sorted(REGISTRY)
