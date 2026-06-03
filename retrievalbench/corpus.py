"""Loading corpora and query sets from disk."""

from __future__ import annotations

import json
from pathlib import Path

from retrievalbench.types import Document, Query


def load_documents(path: str | Path) -> list[Document]:
    """Load documents from a JSONL file.

    Each line is a JSON object with ``id`` and ``text`` (everything else is
    kept as metadata).
    """
    documents = []
    for line in _iter_jsonl(path):
        doc_id = str(line.get("id") or line.get("doc_id"))
        text = line.get("text") or line.get("contents") or ""
        metadata = {k: v for k, v in line.items() if k not in ("id", "doc_id", "text", "contents")}
        documents.append(Document(id=doc_id, text=text, metadata=metadata))
    if not documents:
        raise ValueError(f"No documents found in {path}.")
    return documents


def load_queries(path: str | Path) -> list[Query]:
    """Load queries from a JSONL file.

    Each line has ``id`` and ``text`` and an optional ``relevant`` mapping of
    ``{document_id: relevance_grade}`` for computing IR metrics.
    """
    queries = []
    for line in _iter_jsonl(path):
        q_id = str(line.get("id") or line.get("query_id"))
        text = line.get("text") or line.get("query") or ""
        relevant = {str(k): int(v) for k, v in (line.get("relevant") or {}).items()}
        queries.append(Query(id=q_id, text=text, relevant=relevant))
    if not queries:
        raise ValueError(f"No queries found in {path}.")
    return queries


def _iter_jsonl(path: str | Path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    with p.open(encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                yield json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {p}: {exc}") from exc
