from sqlalchemy import Float, ForeignKey, Integer, JSON, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin


class Evaluation(Base, TimestampMixin):
    __tablename__ = "evaluations"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    trace_id: Mapped[int] = mapped_column(ForeignKey("traces.id", ondelete="CASCADE"), index=True)

    hallucination_score: Mapped[float] = mapped_column(Float)
    confidence_score: Mapped[float] = mapped_column(Float)
    reasoning_depth: Mapped[int] = mapped_column(Integer)
    tool_usage_effectiveness: Mapped[float] = mapped_column(Float)
    response_quality: Mapped[float] = mapped_column(Float)

    issues: Mapped[list] = mapped_column(JSON, default=list)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    evaluator_version: Mapped[str] = mapped_column(String(64), default="heuristic-v1")

    trace = relationship("Trace", back_populates="evaluations")
