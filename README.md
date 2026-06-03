# RetrievalBench

**Benchmark retrieval strategies — BM25, dense embeddings, hybrid, and reranking — with LLM-based quality scoring across configurable evaluation dimensions.**

[![CI](https://github.com/anajib527/OpenSourceRank/actions/workflows/ci.yml/badge.svg)](https://github.com/anajib527/OpenSourceRank/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

RetrievalBench answers a question every RAG/search project eventually hits: *which retrieval strategy actually works best on **my** data?* It runs the same queries through multiple retrievers and scores them two ways:

- **Classic IR metrics** (nDCG, recall, MRR, MAP, precision, hit-rate) when you have ground-truth relevance labels.
- **LLM-as-judge quality scoring** across dimensions *you* define (relevance, specificity, faithfulness, …) — no labels required.

It's built on Python, [FAISS](https://github.com/facebookresearch/faiss), and [HuggingFace](https://huggingface.co/) sentence-transformers, and everything is driven by a single YAML file.

---

## Highlights

- **Four retrieval strategies, one interface** — lexical BM25, dense bi-encoder retrieval (HF + FAISS), hybrid fusion (Reciprocal Rank Fusion), and cross-encoder reranking.
- **Composable** — build a `hybrid` from any retrievers, or stack a `rerank` stage on any base retriever, just by referencing them by name in YAML.
- **LLM-as-judge with configurable dimensions** — define your own quality axes with weights; swap judge backends between a deterministic offline mock, Anthropic, OpenAI, or a local HuggingFace model.
- **Runs offline out of the box** — `retrievalbench demo` benchmarks a built-in dataset with zero downloads and zero API keys. The heavy ML stack is an optional extra.
- **Real outputs** — a colorized terminal table (best score per column highlighted), plus Markdown and JSON exports for your reports and dashboards.

## Install

```bash
# Core: BM25, metrics, hybrid fusion, mock judge — pure-Python, installs anywhere.
pip install -e .

# Add dense retrieval + reranking (sentence-transformers, FAISS, torch):
pip install -e ".[dense]"

# Add hosted LLM judges:
pip install -e ".[anthropic]"   # or ".[openai]"
```

> The core install deliberately avoids the multi-gigabyte ML stack so you can try the tool and run CI instantly. Dense/rerank dependencies are pulled in only when you need them.

## Quickstart

```bash
# 1. Zero-setup demo on the built-in dataset (no models, no keys):
retrievalbench demo

# 2. Scaffold a config you can edit:
retrievalbench init -o retrievalbench.yaml

# 3. Run a full benchmark:
retrievalbench run -c retrievalbench.yaml -o results/
```

Example output:

```
                             RetrievalBench results
┏━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━┳━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━┓
┃ retriever   ┃ ndcg@10┃ recall@10┃ mrr ┃ judge:relev ┃ judge:overall ┃ index_s ┃ q_ms ┃
┡━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━╇━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━┩
│ bm25        │ 0.704  │ 0.750    │0.74 │ 0.61        │ 0.58          │ 0.08    │ 0.12 │
│ dense-minilm│ 0.781  │ 0.812    │0.80 │ 0.69        │ 0.66          │ 1.42    │ 3.10 │
│ hybrid-rrf  │ 0.823  │ 0.875    │0.84 │ 0.71        │ 0.69          │ 1.51    │ 3.40 │
│ bm25+rerank │ 0.851  │ 0.875    │0.88 │ 0.74        │ 0.72          │ 0.09    │ 22.7 │
└─────────────┴────────┴──────────┴─────┴─────────────┴───────────────┴─────────┴──────┘
```

## Data format

Both files are JSONL (one JSON object per line).

**`corpus.jsonl`**
```json
{"id": "d1", "text": "FAISS is a library for efficient similarity search over dense vectors."}
```

**`queries.jsonl`** — `relevant` is optional and only used for the classic IR metrics (graded relevance: `2` = highly relevant, `1` = relevant):
```json
{"id": "q1", "text": "What is FAISS used for?", "relevant": {"d1": 2, "d6": 1}}
```

See [`examples/`](examples/) for complete sample files.

## Configuration

A benchmark is fully described by one YAML file (see [`configs/example.yaml`](configs/example.yaml)):

```yaml
corpus: examples/corpus.jsonl
queries: examples/queries.jsonl
top_k: 10
metrics: [ndcg@10, recall@10, mrr, hit_rate@10]   # name@k overrides the cutoff

retrievers:
  - type: bm25
    name: bm25
    params: { k1: 1.5, b: 0.75 }

  - type: dense
    name: dense-minilm
    params: { model: sentence-transformers/all-MiniLM-L6-v2 }

  - type: hybrid
    name: hybrid-rrf
    params:
      components: [bm25, dense-minilm]   # reference other retrievers by name
      rrf_k: 60
      weights: [1.0, 1.0]

  - type: rerank
    name: bm25+rerank
    params:
      base: bm25
      model: cross-encoder/ms-marco-MiniLM-L-6-v2
      top_n: 50

judge:
  enabled: true
  provider: mock              # mock | anthropic | openai | huggingface
  judge_top_k: 3             # retrieved docs per query to score
  params: {}                 # e.g. { model: claude-haiku-4-5-20251001 }
  dimensions:
    - { name: relevance,    description: How directly the document answers the query., weight: 2.0 }
    - { name: specificity,  description: How precise and on-topic the document is. }
    - { name: faithfulness, description: Whether the document's claims are self-consistent. }

output:
  formats: [table, markdown, json]
  path: results
```

### Retrieval strategies

| `type`   | What it does | Key params |
|----------|--------------|------------|
| `bm25`   | Okapi BM25 lexical ranking | `k1`, `b` |
| `dense`  | HF sentence-embedding retrieval indexed in FAISS (cosine via inner product on normalized vectors) | `model`, `batch_size`, `device` |
| `hybrid` | Reciprocal Rank Fusion of two or more retrievers | `components`, `rrf_k`, `weights` |
| `rerank` | Cross-encoder reranking of a base retriever's top-`n` candidates | `base`, `model`, `top_n` |

`components` and `base` accept either the **name** of another configured retriever or an **inline** retriever block.

### LLM-as-judge

For each query, the judge scores the top `judge_top_k` retrieved documents on every dimension you define, normalizes each to `[0, 1]`, and reports the per-dimension average plus a weight-aggregated `judge:overall`. Because it needs no ground-truth labels, it's the right tool when you have a corpus but no relevance judgments.

Backends (`provider`):

| Provider | Requirements | Notes |
|----------|--------------|-------|
| `mock` | none | Deterministic lexical-overlap scorer for tests/CI/demos. Not a real judge. |
| `anthropic` | `pip install '.[anthropic]'`, `ANTHROPIC_API_KEY` | Defaults to a Claude Haiku model. |
| `openai` | `pip install '.[openai]'`, `OPENAI_API_KEY` | |
| `huggingface` | `pip install '.[dense]'` | Local instruction-tuned generation model. |

## Programmatic use

```python
from retrievalbench.config import load_config
from retrievalbench.evaluation import run_benchmark
from retrievalbench.report import to_dict

result = run_benchmark(load_config("retrievalbench.yaml"))
print(to_dict(result))
```

## Architecture

> **Docs:**
> [`docs/DEEP_DIVE.md`](docs/DEEP_DIVE.md) — illustrated explainer with diagrams:
> what each retriever model does, the metric definitions with worked examples,
> and the LLM-judge mechanics.
> [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) — code-level flow and
> file-by-file reference.

```
retrievalbench/
├── types.py            # Document / Query / ScoredDocument
├── corpus.py           # JSONL loaders
├── datasets.py         # built-in offline demo corpus + qrels
├── config.py           # pydantic config models + YAML loader
├── factory.py          # config -> retriever/judge objects (resolves references)
├── retrievers/         # bm25, dense (FAISS+HF), hybrid (RRF), reranker
├── scoring/
│   ├── ir_metrics.py   # nDCG, recall, MRR, MAP, precision, hit-rate
│   └── llm_judge.py    # judge interface + mock/anthropic/openai/hf backends
├── evaluation.py       # orchestration + result aggregation
├── report.py           # rich table / markdown / json
└── cli.py              # typer CLI: run / demo / init / version
```

## Extending

**A new retriever:** subclass `retrievalbench.retrievers.base.Retriever` (implement `index` and `retrieve`) and register it in `factory.py`.

**A new judge backend:** subclass `retrievalbench.scoring.llm_judge.LLMJudge` (implement `_generate`) and add it to `_JUDGE_BACKENDS`. The shared prompt builder and robust JSON parser are reused for you.

## Development

```bash
pip install -e ".[dev]"
pytest          # full suite runs offline, no model downloads
ruff check .
```

## License

[MIT](LICENSE)
