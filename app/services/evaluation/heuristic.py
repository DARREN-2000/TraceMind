import re
from typing import Any

from app.services.evaluation.base import BaseEvaluator
from app.services.tool_tracker import evaluate_tool_usage


class HeuristicEvaluator(BaseEvaluator):
    name = "heuristic-v1"

    async def evaluate(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = payload["response"]
        steps = payload["steps"]
        tools = payload["tools"]
        intermediate = payload.get("intermediate_responses", [])

        tool_effectiveness, tool_metrics, tool_issues = evaluate_tool_usage(tools, response)
        hallucination_score = self._hallucination_score(response, tools, intermediate)
        confidence_score = max(0.0, min(1.0, (1 - hallucination_score) * 0.65 + tool_effectiveness * 0.35))
        response_quality = self._response_quality(response, len(steps), hallucination_score)

        issues = list(tool_issues)
        if hallucination_score > 0.65:
            issues.append("Elevated hallucination risk detected from weak evidence grounding.")
        if response_quality < 0.5:
            issues.append("Response quality is below target threshold.")

        return {
            "hallucination_score": round(hallucination_score, 4),
            "confidence_score": round(confidence_score, 4),
            "reasoning_depth": len(steps),
            "tool_usage_effectiveness": round(tool_effectiveness, 4),
            "response_quality": round(response_quality, 4),
            "issues": issues,
            "metrics": {
                **tool_metrics,
                "response_length": len(response),
                "step_count": len(steps),
            },
            "evaluator_version": self.name,
        }

    def _hallucination_score(self, response: str, tools: list[dict[str, Any]], intermediate: list[str]) -> float:
        sentence_count = max(len(re.findall(r"[.!?]", response)), 1)
        claim_density = min(1.0, len(re.findall(r"\b\d+\b|\b[A-Z][a-z]{2,}\b", response)) / (sentence_count * 6))

        evidence_text = " ".join([str(t.get("output", "")) for t in tools] + intermediate).lower()
        response_tokens = [tok for tok in re.findall(r"[a-zA-Z]{4,}", response.lower()) if tok not in {"this", "that", "with", "from"}]
        grounded_tokens = sum(1 for tok in set(response_tokens[:120]) if tok in evidence_text)
        grounding_ratio = grounded_tokens / max(len(set(response_tokens[:120])), 1)

        no_tool_penalty = 0.2 if not tools else 0.0
        return max(0.0, min(1.0, claim_density * 0.6 + (1 - grounding_ratio) * 0.4 + no_tool_penalty))

    def _response_quality(self, response: str, depth: int, hallucination: float) -> float:
        completeness = min(1.0, len(response) / 450)
        depth_factor = min(1.0, depth / 6)
        return max(0.0, min(1.0, completeness * 0.45 + depth_factor * 0.25 + (1 - hallucination) * 0.30))
