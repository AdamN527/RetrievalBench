"""A tiny built-in dataset so the tool runs end-to-end with zero setup.

It is a toy "developer FAQ" corpus with hand-labelled relevance judgments,
intended for demos, tests, and smoke-checking a config — not for drawing real
conclusions about retrieval quality.
"""

from __future__ import annotations

from retrievalbench.types import Document, Query

_DOCS = [
    ("d1", "FAISS is a library for efficient similarity search and clustering of dense vectors."),
    ("d2", "BM25 is a bag-of-words ranking function used by search engines to score lexical relevance."),
    ("d3", "Cross-encoder rerankers jointly encode the query and document for higher precision."),
    ("d4", "Sentence-transformers produce dense embeddings well suited to semantic search."),
    ("d5", "Reciprocal Rank Fusion combines multiple ranked lists into a single robust ranking."),
    ("d6", "HNSW is an approximate nearest neighbor graph index supported by FAISS."),
    ("d7", "TF-IDF weights terms by frequency in a document against their rarity in the corpus."),
    ("d8", "Hybrid search blends lexical BM25 with dense embedding retrieval for better recall."),
    ("d9", "Recall measures how many relevant documents a system retrieves out of all relevant ones."),
    ("d10", "nDCG rewards placing highly relevant documents near the top of the ranking."),
    ("d11", "An inverted index maps each term to the list of documents that contain it."),
    ("d12", "Cosine similarity compares the angle between two vectors regardless of magnitude."),
    ("d13", "Chunking long documents improves retrieval granularity in RAG pipelines."),
    ("d14", "An LLM-as-judge scores answer quality along dimensions like relevance and faithfulness."),
    ("d15", "Quantization shrinks embedding indexes to reduce memory at a small accuracy cost."),
]

# query text + relevance judgments (graded: 2 = highly relevant, 1 = relevant)
_QUERIES = [
    ("q1", "What is FAISS used for?", {"d1": 2, "d6": 1, "d15": 1}),
    ("q2", "How does BM25 rank documents?", {"d2": 2, "d7": 1, "d11": 1}),
    ("q3", "What does a cross-encoder reranker do?", {"d3": 2}),
    ("q4", "How does hybrid search work?", {"d8": 2, "d5": 1, "d4": 1, "d2": 1}),
    ("q5", "How is retrieval quality measured?", {"d9": 2, "d10": 2, "d14": 1}),
    ("q6", "How do dense embeddings enable semantic search?", {"d4": 2, "d12": 1, "d1": 1}),
]


def demo_documents() -> list[Document]:
    return [Document(id=i, text=t) for i, t in _DOCS]


def demo_queries() -> list[Query]:
    return [Query(id=i, text=t, relevant=r) for i, t, r in _QUERIES]
