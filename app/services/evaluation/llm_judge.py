from typing import Any

import httpx

from app.core.config import get_settings
from app.services.evaluation.base import BaseEvaluator


class LLMJudgeEvaluator(BaseEvaluator):
    name = "llm-judge-v1"

    def __init__(self) -> None:
        self.settings = get_settings()

    async def evaluate(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.settings.enable_llm_judge or not self.settings.openai_api_key:
            return {
                "hallucination_score": payload["base"]["hallucination_score"],
                "confidence_score": payload["base"]["confidence_score"],
                "response_quality": payload["base"]["response_quality"],
                "issues": [],
                "metrics": {"llm_judge": "disabled"},
            }

        prompt = (
            "You are evaluating response quality and factual reliability. "
            "Return strict JSON with fields: hallucination_score, confidence_score, response_quality, issues. "
            f"PROMPT: {payload['prompt']}\n"
            f"RESPONSE: {payload['response']}\n"
            f"TOOL EVIDENCE: {payload['tools']}"
        )

        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.settings.openai_model,
            "messages": [
                {"role": "system", "content": "You are a strict evaluator."},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
        }

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post("https://api.openai.com/v1/chat/completions", headers=headers, json=body)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            judged = httpx.Response(200, content=content).json()

        return {
            "hallucination_score": float(judged.get("hallucination_score", payload["base"]["hallucination_score"])),
            "confidence_score": float(judged.get("confidence_score", payload["base"]["confidence_score"])),
            "response_quality": float(judged.get("response_quality", payload["base"]["response_quality"])),
            "issues": judged.get("issues", []),
            "metrics": {"llm_judge": "enabled", "raw": judged},
        }
