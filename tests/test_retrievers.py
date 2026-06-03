import pytest

from retrievalbench.retrievers import BM25Retriever, HybridRetriever
from retrievalbench.retrievers.base import Retriever, assign_ranks
from retrievalbench.types import Document, ScoredDocument

DOCS = [
    Document(id="d1", text="the cat sat on the mat"),
    Document(id="d2", text="dogs are loyal animals and great pets"),
    Document(id="d3", text="a cat is an independent animal"),
    Document(id="d4", text="quantum computing uses qubits"),
]


def test_bm25_ranks_relevant_first():
    r = BM25Retriever()
    r.index(DOCS)
    results = r.retrieve("cat animal", k=3)
    assert results[0].rank == 1
    ids = [sd.id for sd in results]
    assert "d3" in ids[:2]  # 'cat' + 'animal' both appear in d3


def test_bm25_requires_index():
    with pytest.raises(RuntimeError):
        BM25Retriever().retrieve("x", 3)


def test_bm25_respects_k():
    r = BM25Retriever()
    r.index(DOCS)
    assert len(r.retrieve("cat", k=2)) == 2


class _StubRetriever(Retriever):
    """Returns a fixed ranking, ignoring the query, for deterministic fusion tests."""

    def __init__(self, name, order):
        self.name = name
        self._order = order
        self._by_id = {d.id: d for d in DOCS}

    def index(self, documents):
        pass

    def retrieve(self, query, k):
        results = [ScoredDocument(self._by_id[i], score=1.0) for i in self._order[:k]]
        return assign_ranks(results)


def test_hybrid_rrf_fuses_rankings():
    a = _StubRetriever("a", ["d1", "d2", "d3"])
    b = _StubRetriever("b", ["d2", "d3", "d1"])
    hybrid = HybridRetriever([a, b], rrf_k=60)
    hybrid.index(DOCS)
    results = hybrid.retrieve("anything", k=3)
    # d2 (rank 2 + rank 1) outranks d1 (rank 1 + rank 3) and d3 (rank 3 + rank 2).
    assert [sd.id for sd in results] == ["d2", "d1", "d3"]
    assert [sd.rank for sd in results] == [1, 2, 3]


def test_hybrid_consensus_top_rank_wins():
    a = _StubRetriever("a", ["d1", "d2", "d3"])
    b = _StubRetriever("b", ["d1", "d3", "d2"])
    hybrid = HybridRetriever([a, b])
    hybrid.index(DOCS)
    # d1 is rank 1 in both lists -> unambiguous winner.
    assert hybrid.retrieve("anything", k=3)[0].id == "d1"


def test_hybrid_weights_validation():
    a = _StubRetriever("a", ["d1"])
    with pytest.raises(ValueError):
        HybridRetriever([a], weights=[1.0, 2.0])


def test_hybrid_requires_components():
    with pytest.raises(ValueError):
        HybridRetriever([])
