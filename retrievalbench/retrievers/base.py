"""Retriever interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from retrievalbench.types import Document, ScoredDocument


class Retriever(ABC):
    """Common interface for all retrieval strategies.

    A retriever is built from a config, indexes a corpus once, then answers
    queries by returning the top-``k`` scored documents.
    """

    #: Human-readable name used in result tables. Set by subclasses/config.
    name: str = "retriever"

    @abstractmethod
    def index(self, documents: Sequence[Document]) -> None:
        """Build whatever index structure the strategy needs."""

    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[ScoredDocument]:
        """Return up to ``k`` documents ranked best-first."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(name={self.name!r})"


def assign_ranks(results: list[ScoredDocument]) -> list[ScoredDocument]:
    """Populate ``rank`` (1-based) on an already-sorted result list."""
    for i, sd in enumerate(results):
        sd.rank = i + 1
    return results
