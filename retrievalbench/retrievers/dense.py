"""Dense retrieval with HuggingFace sentence embeddings + FAISS."""

from __future__ import annotations

from collections.abc import Sequence

from retrievalbench.retrievers.base import Retriever, assign_ranks
from retrievalbench.types import Document, ScoredDocument


class DenseRetriever(Retriever):
    """Bi-encoder dense retrieval.

    Embeds the corpus with a HuggingFace ``sentence-transformers`` model and
    indexes the (L2-normalized) vectors in a FAISS inner-product index, so the
    similarity score is cosine similarity.

    The heavy dependencies (``sentence-transformers``, ``faiss``, ``torch``)
    are imported lazily so the rest of the package works without them.
    """

    def __init__(
        self,
        name: str = "dense",
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
        device: str | None = None,
    ):
        self.name = name
        self.model_name = model
        self.batch_size = batch_size
        self.device = device
        self._model = None
        self._index = None
        self._documents: list[Document] = []

    def _ensure_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise ImportError(
                    "DenseRetriever requires the 'dense' extra: "
                    "pip install 'retrievalbench[dense]'"
                ) from exc
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def _encode(self, texts: Sequence[str]):
        import numpy as np

        model = self._ensure_model()
        vecs = model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return np.asarray(vecs, dtype="float32")

    def index(self, documents: Sequence[Document]) -> None:
        try:
            import faiss
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "DenseRetriever requires the 'dense' extra: pip install 'retrievalbench[dense]'"
            ) from exc

        self._documents = list(documents)
        embeddings = self._encode([d.text for d in self._documents])
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        self._index = index

    def retrieve(self, query: str, k: int) -> list[ScoredDocument]:
        if self._index is None:
            raise RuntimeError("DenseRetriever.index() must be called before retrieve().")

        q = self._encode([query])
        k = min(k, len(self._documents))
        scores, ids = self._index.search(q, k)
        results = [
            ScoredDocument(document=self._documents[idx], score=float(score))
            for score, idx in zip(scores[0], ids[0])
            if idx != -1
        ]
        return assign_ranks(results)
