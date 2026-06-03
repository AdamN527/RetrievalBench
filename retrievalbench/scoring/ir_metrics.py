"""Classic information-retrieval metrics computed against ground-truth qrels.

All functions take ``retrieved`` (an ordered list of document ids, best-first)
and ``relevant`` (a mapping of document id -> graded relevance, where >=1 means
relevant) and return a float in [0, 1].
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

# Public metric names recognised by the config/evaluation layer.
SUPPORTED_METRICS = ("recall", "precision", "mrr", "map", "ndcg", "hit_rate")


def recall_at_k(retrieved: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    rel = {d for d, g in relevant.items() if g >= 1}
    if not rel:
        return 0.0
    hits = sum(1 for d in retrieved[:k] if d in rel)
    return hits / len(rel)


def precision_at_k(retrieved: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    rel = {d for d, g in relevant.items() if g >= 1}
    hits = sum(1 for d in retrieved[:k] if d in rel)
    return hits / k


def hit_rate_at_k(retrieved: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """1.0 if at least one relevant doc appears in the top-k, else 0.0."""
    rel = {d for d, g in relevant.items() if g >= 1}
    return 1.0 if any(d in rel for d in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    rel = {d for d, g in relevant.items() if g >= 1}
    for i, d in enumerate(retrieved[:k], start=1):
        if d in rel:
            return 1.0 / i
    return 0.0


def average_precision(retrieved: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    rel = {d for d, g in relevant.items() if g >= 1}
    if not rel:
        return 0.0
    hits = 0
    score = 0.0
    for i, d in enumerate(retrieved[:k], start=1):
        if d in rel:
            hits += 1
            score += hits / i
    return score / min(len(rel), k)


def ndcg_at_k(retrieved: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    """Normalized DCG with graded relevance (uses the ``2^rel - 1`` gain)."""

    def dcg(gains: Sequence[float]) -> float:
        return sum(g / math.log2(i + 2) for i, g in enumerate(gains))

    gains = [(2 ** relevant.get(d, 0) - 1) for d in retrieved[:k]]
    ideal = sorted((2**g - 1 for g in relevant.values()), reverse=True)[:k]
    idcg = dcg(ideal)
    if idcg == 0:
        return 0.0
    return dcg(gains) / idcg


_METRIC_FUNCS = {
    "recall": recall_at_k,
    "precision": precision_at_k,
    "mrr": reciprocal_rank,
    "map": average_precision,
    "ndcg": ndcg_at_k,
    "hit_rate": hit_rate_at_k,
}


def compute_metric(
    metric: str, retrieved: Sequence[str], relevant: Mapping[str, int], k: int
) -> float:
    """Dispatch by metric name. ``metric`` may be ``"ndcg@10"`` or ``"ndcg"``."""
    base, _, suffix = metric.partition("@")
    if suffix:
        k = int(suffix)
    if base not in _METRIC_FUNCS:
        raise ValueError(f"Unknown metric {metric!r}. Supported: {sorted(_METRIC_FUNCS)}")
    return _METRIC_FUNCS[base](retrieved, relevant, k)
