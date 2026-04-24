from typing import Any


def evaluate_tool_usage(tool_calls: list[dict[str, Any]], response: str) -> tuple[float, dict[str, Any], list[str]]:
    if not tool_calls:
        return 0.2, {"tools_used": 0, "evidence_overlap": 0.0}, ["No tools were used for this trace."]

    response_lower = response.lower()
    matched = 0
    for call in tool_calls:
        tool_name = str(call.get("name", "")).lower()
        output_text = str(call.get("output", "")).lower()[:2000]
        if tool_name and tool_name in response_lower:
            matched += 1
            continue
        snippets = [token for token in output_text.split() if len(token) > 5][:25]
        if any(token in response_lower for token in snippets):
            matched += 1

    effectiveness = matched / max(len(tool_calls), 1)
    issues = []
    if effectiveness < 0.4:
        issues.append("Tool outputs appear weakly reflected in the final response.")

    return effectiveness, {"tools_used": len(tool_calls), "evidence_overlap": effectiveness}, issues
