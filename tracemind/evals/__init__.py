"""Evaluation: datasets, scorers, runner, CI gate."""

from .dataset import Dataset
from .gate import GatePolicy, GateVerdict, evaluate
from .runner import CaseOutcome, RunReport, run
from .scorers import REGISTRY, LLMJudge, available, get, register

__all__ = [
    "REGISTRY",
    "CaseOutcome",
    "Dataset",
    "GatePolicy",
    "GateVerdict",
    "LLMJudge",
    "RunReport",
    "available",
    "evaluate",
    "get",
    "register",
    "run",
]
