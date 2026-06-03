"""Declarative benchmark configuration (YAML/dict -> validated models)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import yaml
from pydantic import BaseModel, Field, model_validator


class RetrieverConfig(BaseModel):
    """One retrieval strategy to benchmark."""

    type: str = Field(description="bm25 | dense | hybrid | rerank")
    name: Optional[str] = Field(default=None, description="Label in the results table")
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _default_name(self) -> RetrieverConfig:
        if not self.name:
            self.name = self.type
        return self


class DimensionConfig(BaseModel):
    name: str
    description: str
    min_score: float = 1.0
    max_score: float = 5.0
    weight: float = 1.0


class JudgeConfig(BaseModel):
    enabled: bool = True
    provider: str = "mock"
    params: dict[str, Any] = Field(default_factory=dict)
    judge_top_k: int = Field(default=3, description="Retrieved docs per query to score")
    dimensions: list[DimensionConfig] = Field(default_factory=list)


class OutputConfig(BaseModel):
    formats: list[str] = Field(default_factory=lambda: ["table"])
    path: Optional[str] = None


class BenchmarkConfig(BaseModel):
    """Top-level configuration for a benchmark run."""

    # Either point at files, or leave both unset to use the built-in demo data.
    corpus: Optional[str] = None
    queries: Optional[str] = None
    use_demo_data: bool = False

    top_k: int = 10
    metrics: list[str] = Field(default_factory=lambda: ["ndcg@10", "recall@10", "mrr"])
    retrievers: list[RetrieverConfig] = Field(default_factory=list)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    seed: int = 42

    @model_validator(mode="after")
    def _check_sources(self) -> BenchmarkConfig:
        if not self.retrievers:
            raise ValueError("At least one retriever must be configured.")
        if not self.use_demo_data and not self.corpus:
            raise ValueError("Set 'corpus' (and 'queries') or enable 'use_demo_data'.")
        return self


def load_config(source: Union[str, Path, dict]) -> BenchmarkConfig:
    """Load a config from a YAML path or an already-parsed dict."""
    if isinstance(source, dict):
        return BenchmarkConfig.model_validate(source)
    data = yaml.safe_load(Path(source).read_text())
    return BenchmarkConfig.model_validate(data or {})
