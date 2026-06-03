"""Cross-encoder reranking on top of a first-stage retriever."""

from __future__ import annotations

from collections.abc import Sequence

from retrievalbench.retrievers.base import Retriever, assign_ranks
from retrievalbench.types import Document, ScoredDocument


class RerankRetriever(Retriever):
    """Two-stage retrieval: a fast first stage, then a cross-encoder reranker.

    The ``base`` retriever produces ``top_n`` candidates; a HuggingFace
    cross-encoder then scores each (query, document) pair jointly and the list
    is re-sorted. Cross-encoders are far more accurate than bi-encoders but too
    slow to run over a whole corpus, hence the candidate stage.

    ``sentence-transformers`` is imported lazily (the 'dense' extra).
    """

    def __init__(
        self,
        base: Retriever,
        name: str = "rerank",
        model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_n: int = 50,
        device: str | None = None,
    ):
        self.base = base
        self.name = name
        self.model_name = model
        self.top_n = top_n
        self.device = device
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise ImportError(
                    "RerankRetriever requires the 'dense' extra: "
                    "pip install 'retrievalbench[dense]'"
                ) from exc
            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def index(self, documents: Sequence[Document]) -> None:
        self.base.index(documents)

    def retrieve(self, query: str, k: int) -> list[ScoredDocument]:
        candidates = self.base.retrieve(query, self.top_n)
        if not candidates:
            return []

        model = self._ensure_model()
        pairs = [(query, sd.document.text) for sd in candidates]
        scores = model.predict(pairs)

        reranked = [
            ScoredDocument(document=sd.document, score=float(score))
            for sd, score in zip(candidates, scores)
        ]
        reranked.sort(key=lambda sd: sd.score, reverse=True)
        return assign_ranks(reranked[:k])
