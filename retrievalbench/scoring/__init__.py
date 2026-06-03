"""Scoring: classic IR metrics and LLM-as-judge quality scoring."""

from retrievalbench.scoring.ir_metrics import SUPPORTED_METRICS, compute_metric
from retrievalbench.scoring.llm_judge import (
    Dimension,
    Judgment,
    LLMJudge,
    MockJudge,
    build_judge,
)

__all__ = [
    "SUPPORTED_METRICS",
    "compute_metric",
    "Dimension",
    "Judgment",
    "LLMJudge",
    "MockJudge",
    "build_judge",
]
