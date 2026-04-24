import hashlib
import json

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.session import get_db
from app.models.evaluation import Evaluation
from app.models.step import Step
from app.models.tag import Tag
from app.models.trace import Trace
from app.schemas.trace import (
    AnomalyItem,
    AsyncJobResponse,
    BatchTraceRequest,
    BatchTraceResponse,
    EvaluationOut,
    ModelComparisonItem,
    StepOut,
    SummaryResponse,
    TraceDetailResponse,
    TraceRequest,
    TraceResponse,
)
from app.services.anomaly_detector import detect_anomalies
from app.services.async_jobs import AsyncJobStore
from app.services.cache import EvaluationCache
from app.services.evaluation.manager import EvaluationManager
from app.services.trace_engine import TraceEngine

router = APIRouter()
trace_engine = TraceEngine()
eval_manager = EvaluationManager()
job_store = AsyncJobStore()
cache = EvaluationCache()


async def _ensure_tag(session: AsyncSession, name: str, description: str | None = None) -> Tag:
    result = await session.execute(select(Tag).where(Tag.name == name))
    tag = result.scalar_one_or_none()
    if tag:
        return tag
    tag = Tag(name=name, description=description)
    session.add(tag)
    await session.flush()
    return tag


async def _persist_trace(session: AsyncSession, payload: TraceRequest) -> TraceResponse:
    trace_build = trace_engine.build(payload)
    payload_key = hashlib.sha256(
        json.dumps(
            {
                "prompt": payload.prompt,
                "response": payload.response,
                "model": payload.model,
                "tools": [t.model_dump() for t in payload.tools],
                "intermediate": payload.intermediate_responses,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    cached_eval = await cache.get(payload_key)
    if not cached_eval:
        cached_eval = await eval_manager.evaluate(
            {
                "prompt": payload.prompt,
                "response": payload.response,
                "steps": trace_build["steps"],
                "tools": trace_build["tools"],
                "intermediate_responses": payload.intermediate_responses,
            }
        )
        await cache.set(payload_key, cached_eval)

    total_tokens = (payload.input_tokens or 0) + (payload.output_tokens or 0)
    trace = Trace(
        user_id=payload.user_id,
        prompt=payload.prompt,
        system_message=payload.system_message,
        response=payload.response,
        model=payload.model,
        latency_ms=payload.latency_ms,
        input_tokens=payload.input_tokens,
        output_tokens=payload.output_tokens,
        total_tokens=total_tokens,
        parameters=payload.parameters,
        raw_trace=trace_build["raw_trace"],
    )
    session.add(trace)
    await session.flush()

    for item in trace_build["steps"]:
        step = Step(
            trace_id=trace.id,
            step_order=item["step_id"],
            step_type=item["step_type"],
            description=item["description"],
            input_data=item.get("inputs", {}),
            output_data=item.get("outputs", {}),
            metadata={},
        )
        session.add(step)

    eval_obj = Evaluation(trace_id=trace.id, **cached_eval)
    session.add(eval_obj)

    tags: list[str] = []
    if cached_eval["hallucination_score"] > 0.65:
        tag = await _ensure_tag(session, "hallucination", "High hallucination risk")
        trace.tags.append(tag)
        tags.append(tag.name)
    if cached_eval["tool_usage_effectiveness"] < 0.4:
        tag = await _ensure_tag(session, "tool-failure", "Weak tool integration")
        trace.tags.append(tag)
        tags.append(tag.name)
    if not tags:
        tag = await _ensure_tag(session, "healthy", "No major issue detected")
        trace.tags.append(tag)
        tags.append(tag.name)

    await session.commit()
    return TraceResponse(
        trace_id=trace.id,
        trace=[StepOut(**s) for s in trace_build["steps"]],
        hallucination_score=cached_eval["hallucination_score"],
        confidence_score=cached_eval["confidence_score"],
        issues=cached_eval["issues"],
        tags=tags,
    )


@router.on_event("startup")
async def startup_cache() -> None:
    await cache.initialize()


@router.post("/trace", response_model=TraceResponse)
async def create_trace(payload: TraceRequest, db: AsyncSession = Depends(get_db)) -> TraceResponse:
    return await _persist_trace(db, payload)


@router.post("/trace/async", response_model=AsyncJobResponse)
async def create_trace_async(payload: TraceRequest) -> AsyncJobResponse:
    job_id = job_store.create()

    async def _task() -> dict:
        async for db in get_db():
            response = await _persist_trace(db, payload)
            return response.model_dump()
        return {}

    job_store.launch(job_id, _task)
    return AsyncJobResponse(job_id=job_id, status="queued")


@router.get("/jobs/{job_id}")
async def get_job(job_id: str) -> dict:
    job = job_store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.post("/trace/batch", response_model=BatchTraceResponse)
async def create_trace_batch(payload: BatchTraceRequest, db: AsyncSession = Depends(get_db)) -> BatchTraceResponse:
    results = []
    for item in payload.traces:
        result = await _persist_trace(db, item)
        results.append(result)
    return BatchTraceResponse(results=results)


@router.get("/traces/{trace_id}", response_model=TraceDetailResponse)
async def get_trace(trace_id: int, db: AsyncSession = Depends(get_db)) -> TraceDetailResponse:
    stmt = (
        select(Trace)
        .options(selectinload(Trace.steps), selectinload(Trace.evaluations), selectinload(Trace.tags))
        .where(Trace.id == trace_id)
    )
    result = await db.execute(stmt)
    trace = result.scalar_one_or_none()
    if not trace:
        raise HTTPException(status_code=404, detail="Trace not found")

    steps = sorted(trace.steps, key=lambda s: s.step_order)
    return TraceDetailResponse(
        trace_id=trace.id,
        prompt=trace.prompt,
        response=trace.response,
        model=trace.model,
        created_at=trace.created_at,
        steps=[
            StepOut(
                step_id=s.step_order,
                step_type=s.step_type,
                description=s.description,
                inputs=s.input_data,
                outputs=s.output_data,
            )
            for s in steps
        ],
        evaluations=[
            EvaluationOut(
                hallucination_score=e.hallucination_score,
                confidence_score=e.confidence_score,
                reasoning_depth=e.reasoning_depth,
                tool_usage_effectiveness=e.tool_usage_effectiveness,
                response_quality=e.response_quality,
                issues=e.issues,
                metrics=e.metrics,
            )
            for e in trace.evaluations
        ],
        tags=[tag.name for tag in trace.tags],
    )


@router.get("/analytics/summary", response_model=SummaryResponse)
async def get_summary(db: AsyncSession = Depends(get_db)) -> SummaryResponse:
    total = await db.scalar(select(func.count(Trace.id))) or 0
    aggregates = await db.execute(
        select(
            func.avg(Evaluation.hallucination_score),
            func.avg(Evaluation.confidence_score),
            func.avg(Evaluation.response_quality),
        )
    )
    avg_h, avg_c, avg_q = aggregates.one()
    return SummaryResponse(
        total_traces=total,
        avg_hallucination=round(float(avg_h or 0), 4),
        avg_confidence=round(float(avg_c or 0), 4),
        avg_response_quality=round(float(avg_q or 0), 4),
    )


@router.get("/analytics/model-comparison", response_model=list[ModelComparisonItem])
async def model_comparison(db: AsyncSession = Depends(get_db)) -> list[ModelComparisonItem]:
    stmt = (
        select(
            Trace.model,
            func.count(Trace.id),
            func.avg(Evaluation.hallucination_score),
            func.avg(Evaluation.confidence_score),
            func.avg(Evaluation.response_quality),
        )
        .join(Evaluation, Evaluation.trace_id == Trace.id)
        .group_by(Trace.model)
        .order_by(func.count(Trace.id).desc())
    )
    rows = (await db.execute(stmt)).all()
    return [
        ModelComparisonItem(
            model=model,
            traces=traces,
            hallucination=round(float(h or 0), 4),
            confidence=round(float(c or 0), 4),
            quality=round(float(q or 0), 4),
        )
        for model, traces, h, c, q in rows
    ]


@router.get("/analytics/failure-patterns")
async def failure_patterns(db: AsyncSession = Depends(get_db)) -> dict:
    stmt = (
        select(Tag.name, func.count(Tag.id))
        .join(Trace.tags)
        .group_by(Tag.name)
        .order_by(func.count(Tag.id).desc())
    )
    rows = (await db.execute(stmt)).all()
    return {"patterns": [{"tag": tag, "count": count} for tag, count in rows]}


@router.get("/analytics/anomalies", response_model=list[AnomalyItem])
async def anomalies(db: AsyncSession = Depends(get_db)) -> list[AnomalyItem]:
    stmt = select(Trace.id, Trace.model, Evaluation.hallucination_score, Evaluation.response_quality).join(
        Evaluation, Evaluation.trace_id == Trace.id
    )
    rows = (await db.execute(stmt)).all()
    found = detect_anomalies(rows)
    return [AnomalyItem(**item) for item in found]
