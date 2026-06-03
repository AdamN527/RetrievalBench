"""Hybrid retrieval via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from collections.abc import Sequence

from retrievalbench.retrievers.base import Retriever, assign_ranks
from retrievalbench.types import Document, ScoredDocument


class HybridRetriever(Retriever):
    """Fuse several retrievers' rankings with Reciprocal Rank Fusion.

    RRF combines rankings without needing to calibrate the underlying scores
    (which is why it pairs lexical BM25 with cosine-similarity dense retrieval
    so well). Each document accrues ``weight / (rrf_k + rank)`` from every
    retriever that returned it.

    Reference: Cormack, Clarke & Buettcher (2009).
    """

    def __init__(
        self,
        components: Sequence[Retriever],
        name: str = "hybrid",
        rrf_k: int = 60,
        weights: Sequence[float] | None = None,
        candidate_multiplier: int = 5,
    ):
        if not components:
            raise ValueError("HybridRetriever needs at least one component retriever.")
        if weights is not None and len(weights) != len(components):
            raise ValueError("weights must have one entry per component retriever.")
        self.name = name
        self.components = list(components)
        self.rrf_k = rrf_k
        self.weights = list(weights) if weights is not None else [1.0] * len(components)
        self.candidate_multiplier = candidate_multiplier

    def index(self, documents: Sequence[Document]) -> None:
        for component in self.components:
            component.index(documents)

    def retrieve(self, query: str, k: int) -> list[ScoredDocument]:
        # Pull a deeper candidate pool from each component so fusion has room.
        pool = max(k * self.candidate_multiplier, k)
        fused_scores: dict[str, float] = {}
        docs: dict[str, Document] = {}

        for component, weight in zip(self.components, self.weights):
            for sd in component.retrieve(query, pool):
                docs[sd.id] = sd.document
                fused_scores[sd.id] = fused_scores.get(sd.id, 0.0) + weight / (
                    self.rrf_k + sd.rank
                )

        ranked_ids = sorted(fused_scores, key=lambda d: fused_scores[d], reverse=True)[:k]
        results = [
            ScoredDocument(document=docs[doc_id], score=fused_scores[doc_id])
            for doc_id in ranked_ids
        ]
        return assign_ranks(results)
