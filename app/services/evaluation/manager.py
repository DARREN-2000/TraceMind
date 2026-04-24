from typing import Any

from app.services.evaluation.heuristic import HeuristicEvaluator
from app.services.evaluation.llm_judge import LLMJudgeEvaluator


class EvaluationManager:
    def __init__(self) -> None:
        self.base_evaluator = HeuristicEvaluator()
        self.llm_judge = LLMJudgeEvaluator()

    async def evaluate(self, payload: dict[str, Any]) -> dict[str, Any]:
        base = await self.base_evaluator.evaluate(payload)
        judge = await self.llm_judge.evaluate({**payload, "base": base})

        hallucination = (base["hallucination_score"] * 0.7) + (judge["hallucination_score"] * 0.3)
        confidence = (base["confidence_score"] * 0.7) + (judge["confidence_score"] * 0.3)
        quality = (base["response_quality"] * 0.7) + (judge["response_quality"] * 0.3)

        issues = list(dict.fromkeys(base.get("issues", []) + judge.get("issues", [])))

        return {
            **base,
            "hallucination_score": round(hallucination, 4),
            "confidence_score": round(confidence, 4),
            "response_quality": round(quality, 4),
            "issues": issues,
            "metrics": {**base.get("metrics", {}), "judge": judge.get("metrics", {})},
            "evaluator_version": "composite-v1",
        }
