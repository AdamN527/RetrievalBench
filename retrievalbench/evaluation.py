"""Run a benchmark: index each retriever, retrieve, score, aggregate."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import mean

from retrievalbench.config import BenchmarkConfig
from retrievalbench.corpus import load_documents, load_queries
from retrievalbench.datasets import demo_documents, demo_queries
from retrievalbench.factory import (
    build_all_retrievers,
    build_dimensions,
    build_judge_from_config,
)
from retrievalbench.scoring.ir_metrics import compute_metric
from retrievalbench.scoring.llm_judge import Dimension, LLMJudge
from retrievalbench.types import Document, Query


@dataclass
class RetrieverResult:
    """Aggregated scores for a single retrieval strategy."""

    name: str
    metrics: dict[str, float] = field(default_factory=dict)
    judge_scores: dict[str, float] = field(default_factory=dict)
    judge_overall: float | None = None
    index_seconds: float = 0.0
    avg_query_ms: float = 0.0


@dataclass
class BenchmarkResult:
    """Everything produced by a benchmark run."""

    retrievers: list[RetrieverResult]
    metrics: list[str]
    dimensions: list[str]
    num_documents: int
    num_queries: int
    judge_provider: str | None = None


def _load_data(config: BenchmarkConfig) -> tuple[list[Document], list[Query]]:
    if config.use_demo_data or not config.corpus:
        return demo_documents(), demo_queries()
    documents = load_documents(config.corpus)
    queries = load_queries(config.queries) if config.queries else demo_queries()
    return documents, queries


def _has_qrels(queries: Sequence[Query]) -> bool:
    return any(q.relevant for q in queries)


def _score_with_judge(
    judge: LLMJudge,
    dimensions: Sequence[Dimension],
    query_text: str,
    retrieved_docs: Sequence[Document],
) -> dict[str, list[float]]:
    """Return normalized [0,1] per-dimension scores for the judged docs."""
    per_dim: dict[str, list[float]] = {d.name: [] for d in dimensions}
    for doc in retrieved_docs:
        judgment = judge.judge(query_text, doc.text, dimensions)
        for d in dimensions:
            per_dim[d.name].append(d.normalize(judgment.scores[d.name]))
    return per_dim


def run_benchmark(config: BenchmarkConfig, progress=None) -> BenchmarkResult:
    """Execute the benchmark described by ``config``.

    ``progress`` is an optional callable ``(message: str) -> None`` for UIs.
    """
    documents, queries = _load_data(config)
    retrievers = build_all_retrievers(config)

    judge = None
    dimensions: list[Dimension] = []
    if config.judge.enabled and config.judge.dimensions:
        judge = build_judge_from_config(config.judge)
        dimensions = build_dimensions(config.judge)

    compute_ir = _has_qrels(queries)
    results: list[RetrieverResult] = []

    for retriever in retrievers:
        if progress:
            progress(f"Indexing {retriever.name} ...")
        t0 = time.perf_counter()
        retriever.index(documents)
        index_seconds = time.perf_counter() - t0

        metric_acc: dict[str, list[float]] = {m: [] for m in config.metrics}
        judge_acc: dict[str, list[float]] = {d.name: [] for d in dimensions}
        query_times: list[float] = []

        for query in queries:
            qt0 = time.perf_counter()
            retrieved = retriever.retrieve(query.text, config.top_k)
            query_times.append((time.perf_counter() - qt0) * 1000.0)
            retrieved_ids = [sd.id for sd in retrieved]

            if compute_ir:
                for metric in config.metrics:
                    metric_acc[metric].append(
                        compute_metric(metric, retrieved_ids, query.relevant, config.top_k)
                    )

            if judge is not None:
                judged = [sd.document for sd in retrieved[: config.judge.judge_top_k]]
                per_dim = _score_with_judge(judge, dimensions, query.text, judged)
                for name, vals in per_dim.items():
                    if vals:
                        judge_acc[name].append(mean(vals))

        result = RetrieverResult(
            name=retriever.name,
            index_seconds=round(index_seconds, 4),
            avg_query_ms=round(mean(query_times), 3) if query_times else 0.0,
        )
        if compute_ir:
            result.metrics = {m: round(mean(v), 4) if v else 0.0 for m, v in metric_acc.items()}
        if judge is not None:
            result.judge_scores = {
                n: round(mean(v), 4) if v else 0.0 for n, v in judge_acc.items()
            }
            result.judge_overall = round(_weighted_overall(result.judge_scores, dimensions), 4)
        results.append(result)
        if progress:
            progress(f"Done {retriever.name}")

    return BenchmarkResult(
        retrievers=results,
        metrics=config.metrics if compute_ir else [],
        dimensions=[d.name for d in dimensions],
        num_documents=len(documents),
        num_queries=len(queries),
        judge_provider=config.judge.provider if judge is not None else None,
    )


def _weighted_overall(scores: dict[str, float], dimensions: Sequence[Dimension]) -> float:
    total_w = sum(d.weight for d in dimensions)
    if total_w <= 0:
        return 0.0
    return sum(scores.get(d.name, 0.0) * d.weight for d in dimensions) / total_w
