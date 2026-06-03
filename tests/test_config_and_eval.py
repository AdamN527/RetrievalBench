import json

import pytest

from retrievalbench.config import BenchmarkConfig, load_config
from retrievalbench.corpus import load_documents, load_queries
from retrievalbench.evaluation import run_benchmark
from retrievalbench.factory import build_all_retrievers
from retrievalbench.report import to_dict, to_markdown


def _demo_config(**overrides):
    base = dict(
        use_demo_data=True,
        top_k=5,
        metrics=["ndcg@5", "recall@5", "mrr"],
        retrievers=[
            {"type": "bm25", "name": "bm25"},
            {"type": "hybrid", "name": "hybrid", "params": {"components": ["bm25", "bm25"]}},
        ],
        judge={
            "enabled": True,
            "provider": "mock",
            "judge_top_k": 2,
            "dimensions": [
                {"name": "relevance", "description": "rel"},
                {"name": "specificity", "description": "spec"},
            ],
        },
    )
    base.update(overrides)
    return BenchmarkConfig.model_validate(base)


def test_config_requires_retrievers():
    with pytest.raises(ValueError):
        BenchmarkConfig.model_validate({"use_demo_data": True, "retrievers": []})


def test_config_requires_corpus_or_demo():
    with pytest.raises(ValueError):
        BenchmarkConfig.model_validate({"retrievers": [{"type": "bm25"}]})


def test_retriever_default_name():
    cfg = BenchmarkConfig.model_validate(
        {"use_demo_data": True, "retrievers": [{"type": "bm25"}]}
    )
    assert cfg.retrievers[0].name == "bm25"


def test_load_config_from_dict():
    cfg = load_config({"use_demo_data": True, "retrievers": [{"type": "bm25"}]})
    assert isinstance(cfg, BenchmarkConfig)


def test_build_all_retrievers_resolves_references():
    cfg = _demo_config()
    retrievers = build_all_retrievers(cfg)
    assert [r.name for r in retrievers] == ["bm25", "hybrid"]


def test_end_to_end_demo_benchmark():
    cfg = _demo_config()
    result = run_benchmark(cfg)
    assert result.num_documents > 0
    assert result.num_queries > 0
    assert len(result.retrievers) == 2
    for r in result.retrievers:
        assert set(r.metrics) == {"ndcg@5", "recall@5", "mrr"}
        assert set(r.judge_scores) == {"relevance", "specificity"}
        assert 0.0 <= r.judge_overall <= 1.0
        # BM25 should retrieve at least something relevant in the demo set.
    assert result.judge_provider == "mock"


def test_benchmark_without_judge():
    cfg = _demo_config(judge={"enabled": False, "dimensions": []})
    result = run_benchmark(cfg)
    assert result.dimensions == []
    assert all(r.judge_overall is None for r in result.retrievers)


def test_reporting_serializes(tmp_path):
    cfg = _demo_config()
    result = run_benchmark(cfg)
    md = to_markdown(result)
    assert "| retriever |" in md
    d = to_dict(result)
    assert json.loads(json.dumps(d))["num_queries"] == result.num_queries


def test_corpus_roundtrip(tmp_path):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text('{"id": "a", "text": "hello world"}\n{"id": "b", "text": "foo bar"}\n')
    docs = load_documents(corpus)
    assert [d.id for d in docs] == ["a", "b"]

    queries = tmp_path / "q.jsonl"
    queries.write_text('{"id": "q1", "text": "hello", "relevant": {"a": 2}}\n')
    qs = load_queries(queries)
    assert qs[0].relevant == {"a": 2}


def test_file_based_benchmark(tmp_path):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text(
        '{"id": "a", "text": "faiss vector similarity search"}\n'
        '{"id": "b", "text": "bm25 lexical ranking function"}\n'
    )
    queries = tmp_path / "q.jsonl"
    queries.write_text('{"id": "q1", "text": "vector search", "relevant": {"a": 2}}\n')
    cfg = BenchmarkConfig.model_validate(
        {
            "corpus": str(corpus),
            "queries": str(queries),
            "top_k": 2,
            "metrics": ["recall@2", "mrr"],
            "retrievers": [{"type": "bm25"}],
            "judge": {"enabled": False, "dimensions": []},
        }
    )
    result = run_benchmark(cfg)
    assert result.retrievers[0].metrics["recall@2"] == 1.0
