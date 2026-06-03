"""Lexical retrieval with Okapi BM25."""

from __future__ import annotations

import re
from collections.abc import Sequence

from retrievalbench.retrievers.base import Retriever, assign_ranks
from retrievalbench.types import Document, ScoredDocument

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def default_tokenizer(text: str) -> list[str]:
    """Lowercase word-character tokenization. Good enough for a baseline."""
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever(Retriever):
    """Okapi BM25 over the corpus using ``rank_bm25``.

    Parameters mirror the standard BM25 hyperparameters; ``k1`` controls term
    frequency saturation and ``b`` controls length normalization.
    """

    def __init__(self, name: str = "bm25", k1: float = 1.5, b: float = 0.75):
        self.name = name
        self.k1 = k1
        self.b = b
        self._bm25 = None
        self._documents: list[Document] = []

    def index(self, documents: Sequence[Document]) -> None:
        from rank_bm25 import BM25Okapi

        self._documents = list(documents)
        corpus_tokens = [default_tokenizer(d.text) for d in self._documents]
        self._bm25 = BM25Okapi(corpus_tokens, k1=self.k1, b=self.b)

    def retrieve(self, query: str, k: int) -> list[ScoredDocument]:
        if self._bm25 is None:
            raise RuntimeError("BM25Retriever.index() must be called before retrieve().")

        scores = self._bm25.get_scores(default_tokenizer(query))
        # argsort descending without requiring numpy on the caller side.
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        results = [
            ScoredDocument(document=self._documents[i], score=float(scores[i])) for i in order
        ]
        return assign_ranks(results)
