from typing import Any

from app.schemas.trace import TraceRequest
from app.services.reasoning_reconstructor import reconstruct_reasoning_steps


class TraceEngine:
    def build(self, payload: TraceRequest) -> dict[str, Any]:
        tool_dicts = [tool.model_dump() for tool in payload.tools]
        steps = reconstruct_reasoning_steps(
            prompt=payload.prompt,
            response=payload.response,
            tool_calls=tool_dicts,
            intermediate_responses=payload.intermediate_responses,
        )

        trace_graph = {
            "input": {
                "prompt": payload.prompt,
                "system_message": payload.system_message,
                "parameters": payload.parameters,
            },
            "execution": {
                "model": payload.model,
                "latency_ms": payload.latency_ms,
                "token_usage": {
                    "input_tokens": payload.input_tokens,
                    "output_tokens": payload.output_tokens,
                    "total_tokens": (payload.input_tokens or 0) + (payload.output_tokens or 0),
                },
            },
            "steps": steps,
            "output": {"final_response": payload.response},
        }

        return {
            "steps": steps,
            "raw_trace": trace_graph,
            "tools": tool_dicts,
        }
