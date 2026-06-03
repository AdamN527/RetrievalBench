"""Core data types shared across the package."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """A single corpus document."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Query:
    """An evaluation query, optionally with ground-truth relevance judgments.

    ``relevant`` maps document ids to a graded relevance level (>=1 means
    relevant). It is only required for classic IR metrics (nDCG, recall, ...);
    the LLM judge works without ground truth.
    """

    id: str
    text: str
    relevant: dict[str, int] = field(default_factory=dict)


@dataclass
class ScoredDocument:
    """A document returned by a retriever together with its score and rank."""

    document: Document
    score: float
    rank: int = -1

    @property
    def id(self) -> str:
        return self.document.id
