from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCallIn(BaseModel):
    name: str
    input: dict[str, Any] | str | list | None = None
    output: dict[str, Any] | str | list | None = None
    duration_ms: int | None = None


class StepOut(BaseModel):
    step_id: int
    step_type: Literal["reasoning", "tool_call", "decision"]
    description: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)


class TraceRequest(BaseModel):
    prompt: str
    response: str
    model: str
    system_message: str | None = None
    user_id: int | None = None

    tools: list[ToolCallIn] = Field(default_factory=list)
    intermediate_responses: list[str] = Field(default_factory=list)

    parameters: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class EvaluationOut(BaseModel):
    hallucination_score: float
    confidence_score: float
    reasoning_depth: int
    tool_usage_effectiveness: float
    response_quality: float
    issues: list[str]
    metrics: dict[str, Any] = Field(default_factory=dict)


class TraceResponse(BaseModel):
    trace_id: int
    trace: list[StepOut]
    hallucination_score: float
    confidence_score: float
    issues: list[str]
    tags: list[str] = Field(default_factory=list)


class TraceDetailResponse(BaseModel):
    trace_id: int
    prompt: str
    response: str
    model: str
    created_at: datetime
    steps: list[StepOut]
    evaluations: list[EvaluationOut]
    tags: list[str]


class BatchTraceRequest(BaseModel):
    traces: list[TraceRequest]


class BatchTraceResponse(BaseModel):
    results: list[TraceResponse]


class AsyncJobResponse(BaseModel):
    job_id: str
    status: str


class SummaryResponse(BaseModel):
    total_traces: int
    avg_hallucination: float
    avg_confidence: float
    avg_response_quality: float


class ModelComparisonItem(BaseModel):
    model: str
    traces: int
    hallucination: float
    confidence: float
    quality: float


class AnomalyItem(BaseModel):
    trace_id: int
    model: str
    issue: str
    score: float
    baseline: float
