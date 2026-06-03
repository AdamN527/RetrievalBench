"""Build retriever and judge objects from validated configuration."""

from __future__ import annotations

from retrievalbench.config import BenchmarkConfig, JudgeConfig, RetrieverConfig
from retrievalbench.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankRetriever,
    Retriever,
)
from retrievalbench.scoring.llm_judge import Dimension, LLMJudge, build_judge


def _build_simple(cfg: RetrieverConfig) -> Retriever:
    """Build a retriever that has no sub-retriever references."""
    if cfg.type == "bm25":
        return BM25Retriever(name=cfg.name, **cfg.params)
    if cfg.type == "dense":
        return DenseRetriever(name=cfg.name, **cfg.params)
    raise ValueError(f"Unknown simple retriever type {cfg.type!r}")


def _resolve_ref(ref, registry: dict[str, RetrieverConfig]) -> RetrieverConfig:
    """A sub-retriever reference may be a name (str) or an inline config dict."""
    if isinstance(ref, str):
        if ref not in registry:
            raise ValueError(f"Retriever {ref!r} referenced but not defined.")
        return registry[ref]
    return RetrieverConfig.model_validate(ref)


def build_retriever(cfg: RetrieverConfig, registry: dict[str, RetrieverConfig]) -> Retriever:
    """Build a (possibly composite) retriever, resolving references via registry."""
    if cfg.type in ("bm25", "dense"):
        return _build_simple(cfg)

    if cfg.type == "hybrid":
        params = dict(cfg.params)
        refs = params.pop("components", [])
        if not refs:
            raise ValueError(f"hybrid retriever {cfg.name!r} needs a 'components' list.")
        components = [
            build_retriever(_resolve_ref(r, registry), registry) for r in refs
        ]
        return HybridRetriever(components=components, name=cfg.name, **params)

    if cfg.type == "rerank":
        params = dict(cfg.params)
        base_ref = params.pop("base", None)
        if base_ref is None:
            raise ValueError(f"rerank retriever {cfg.name!r} needs a 'base' retriever.")
        base = build_retriever(_resolve_ref(base_ref, registry), registry)
        return RerankRetriever(base=base, name=cfg.name, **params)

    raise ValueError(f"Unknown retriever type {cfg.type!r}")


def build_all_retrievers(config: BenchmarkConfig) -> list[Retriever]:
    """Instantiate every top-level retriever in the config."""
    registry = {rc.name: rc for rc in config.retrievers}
    return [build_retriever(rc, registry) for rc in config.retrievers]


def build_dimensions(judge_cfg: JudgeConfig) -> list[Dimension]:
    return [
        Dimension(
            name=d.name,
            description=d.description,
            min_score=d.min_score,
            max_score=d.max_score,
            weight=d.weight,
        )
        for d in judge_cfg.dimensions
    ]


def build_judge_from_config(judge_cfg: JudgeConfig) -> LLMJudge:
    return build_judge(judge_cfg.provider, **judge_cfg.params)
