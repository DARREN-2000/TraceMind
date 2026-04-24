import re
from typing import Any

DECISION_CUES = ["need", "must", "should", "decide", "determine", "verify", "check", "find"]


def _split_prompt(prompt: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", prompt.strip())
    parts = [p.strip() for p in re.split(r"[?.!]", cleaned) if p.strip()]
    return parts[:5]


def reconstruct_reasoning_steps(
    prompt: str,
    response: str,
    tool_calls: list[dict[str, Any]],
    intermediate_responses: list[str],
) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    step_id = 1

    for part in _split_prompt(prompt):
        lowered = part.lower()
        step_type = "decision" if any(cue in lowered for cue in DECISION_CUES) else "reasoning"
        steps.append(
            {
                "step_id": step_id,
                "step_type": step_type,
                "description": f"Prompt sub-task identified: {part[:180]}",
                "inputs": {"prompt_fragment": part},
                "outputs": {},
            }
        )
        step_id += 1

    for call in tool_calls:
        steps.append(
            {
                "step_id": step_id,
                "step_type": "tool_call",
                "description": f"Tool invoked: {call.get('name', 'unknown')}",
                "inputs": {"tool_input": call.get("input")},
                "outputs": {"tool_output": call.get("output"), "duration_ms": call.get("duration_ms")},
            }
        )
        step_id += 1

    for idx, intermediate in enumerate(intermediate_responses, start=1):
        steps.append(
            {
                "step_id": step_id,
                "step_type": "reasoning",
                "description": f"Intermediate synthesis #{idx}",
                "inputs": {"intermediate_response": intermediate[:500]},
                "outputs": {},
            }
        )
        step_id += 1

    steps.append(
        {
            "step_id": step_id,
            "step_type": "reasoning",
            "description": "Final answer generated from assembled evidence and reasoning path",
            "inputs": {"response_preview": response[:500]},
            "outputs": {"finalized": True},
        }
    )
    return steps
