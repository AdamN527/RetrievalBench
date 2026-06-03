# How RetrievalBench Works

This document explains the internals end-to-end: the data model, how a benchmark
flows through the system, the math behind each retriever and metric, how the
LLM-as-judge scoring works, and where to extend things. File references use
`path:symbol` so you can jump straight to the code.

---

## 1. The big picture

A benchmark is a pure function of a config:

```
YAML config ──▶ run_benchmark(config) ──▶ BenchmarkResult ──▶ table / markdown / json
```

Everything is declarative. You describe *what* to compare (which retrievers,
which metrics, which judge dimensions) in one YAML file; the engine builds the
objects, runs every query through every retriever, scores the results, and
aggregates. There is no hidden global state — the same config always produces
the same structure of results.

The pipeline has five stages:

1. **Load** the corpus and queries (`corpus.py` / `datasets.py`)
2. **Build** retriever and judge objects from config (`factory.py`)
3. **Retrieve** the top-`k` documents for every query (`retrievers/`)
4. **Score** each retriever with IR metrics and/or the LLM judge (`scoring/`)
5. **Aggregate & report** (`evaluation.py` → `report.py`)

```
              ┌─────────────┐
  config.yaml │  config.py  │  validate (pydantic)
              └──────┬──────┘
                     ▼
              ┌─────────────┐      ┌──────────────┐
              │  factory.py │◀────▶│ retrievers/  │  bm25 / dense / hybrid / rerank
              └──────┬──────┘      └──────────────┘
                     ▼
              ┌─────────────┐      ┌──────────────┐
              │evaluation.py│◀────▶│  scoring/    │  ir_metrics + llm_judge
              └──────┬──────┘      └──────────────┘
                     ▼
              ┌─────────────┐
              │  report.py  │  rich table / markdown / json
              └─────────────┘
```

---

## 2. Data model

Three small frozen dataclasses (`retrievalbench/types.py`) flow through the
whole system:

| Type | Fields | Purpose |
|------|--------|---------|
| `Document` | `id`, `text`, `metadata` | One corpus item. |
| `Query` | `id`, `text`, `relevant` | An evaluation query. `relevant` maps `doc_id → graded relevance` (≥1 = relevant) and is **optional** — only IR metrics need it. |
| `ScoredDocument` | `document`, `score`, `rank` | A retriever's output: a document plus its score and 1-based rank. |

Keeping these immutable and dependency-free means every component (retrievers,
metrics, judge) speaks the same language and nothing can mutate another stage's
data.

### Where data comes from

- **Files** — `corpus.py:load_documents` / `load_queries` read JSONL. Each line
  is one JSON object; unknown keys on a document become `metadata`. The loaders
  are tolerant of field aliases (`id`/`doc_id`, `text`/`contents`,
  `text`/`query`).
- **Built-in demo** — `datasets.py` ships a 15-document "developer FAQ" corpus
  with hand-labelled qrels so the tool runs with zero setup
  (`use_demo_data: true`, or the `demo` CLI command).

---

## 3. Stage 1 — Loading

`evaluation.py:_load_data` decides the source:

```python
if config.use_demo_data or not config.corpus:
    return demo_documents(), demo_queries()
documents = load_documents(config.corpus)
queries = load_queries(config.queries) if config.queries else demo_queries()
```

So you can benchmark your own corpus against the demo queries, or supply both.
After loading, `_has_qrels(queries)` checks whether *any* query carries
relevance labels; this single flag decides whether classic IR metrics are
computed at all. The LLM judge does **not** depend on it.

---

## 4. Stage 2 — Building objects from config

### 4.1 Config validation (`config.py`)

The YAML is parsed and validated by pydantic models. The top-level
`BenchmarkConfig` enforces two invariants in a `model_validator`:

- at least one retriever is configured, and
- you either point at a `corpus` or set `use_demo_data: true`.

`RetrieverConfig` auto-fills `name` from `type` when omitted, so the name is
always available as a stable handle.

### 4.2 The factory and reference resolution (`factory.py`)

This is the one genuinely subtle part of the system. Composite retrievers
(`hybrid`, `rerank`) refer to *other* retrievers. In YAML you can write either:

```yaml
- type: hybrid
  params:
    components: [bm25, dense-minilm]   # by name → reuse a configured block
```
or inline:
```yaml
- type: hybrid
  params:
    components:
      - { type: bm25, params: { k1: 1.2 } }   # inline → anonymous block
```

`factory.py:_resolve_ref` handles both: a **string** is looked up in a registry
of all top-level retriever configs (keyed by name); a **dict** is validated into
a fresh `RetrieverConfig`. `build_retriever` then recurses:

```
build_retriever(hybrid)
 ├─ _resolve_ref("bm25")          → build_retriever(bm25)   → BM25Retriever
 └─ _resolve_ref("dense-minilm")  → build_retriever(dense)  → DenseRetriever
 → HybridRetriever([bm25, dense], rrf_k=..., weights=...)
```

Because the recursion builds **new instances** for each reference, every
composite owns its own component objects and indexes them independently — there
is no shared mutable index to worry about. `rerank` works the same way via its
`base` reference.

---

## 5. Stage 3 — Retrieval strategies

Every retriever implements the same two-method interface
(`retrievers/base.py:Retriever`):

```python
def index(self, documents) -> None        # build the index once
def retrieve(self, query, k) -> list[ScoredDocument]   # answer one query
```

`base.py:assign_ranks` is the shared helper that stamps 1-based ranks onto an
already-sorted result list, so ranks are consistent everywhere.

### 5.1 BM25 — lexical (`retrievers/bm25.py`)

Okapi BM25 via `rank_bm25`. Documents are tokenized with a simple
lowercase word-character regex (`default_tokenizer`). BM25 scores a document `D`
for a query `Q` as:

```
score(D, Q) = Σ  IDF(qᵢ) · ( f(qᵢ,D) · (k₁+1) ) / ( f(qᵢ,D) + k₁·(1 − b + b·|D|/avgdl) )
              qᵢ∈Q
```

- `f(qᵢ,D)` — term frequency of query term `qᵢ` in `D`
- `|D|/avgdl` — document length relative to the corpus average
- **`k1`** (default 1.5) controls term-frequency saturation — how quickly extra
  occurrences stop helping.
- **`b`** (default 0.75) controls length normalization — how much long documents
  are penalized.

It's a strong, dependency-light baseline and the only retriever that needs no ML
stack.

### 5.2 Dense — semantic (`retrievers/dense.py`)

A bi-encoder: a HuggingFace `sentence-transformers` model embeds every document
into a vector, and the vectors are stored in a **FAISS** `IndexFlatIP` index.

The key trick: embeddings are **L2-normalized** before indexing
(`normalize_embeddings=True`). For unit vectors, inner product equals cosine
similarity, so an inner-product index gives cosine ranking for free:

```
cos(q, d) = (q · d) / (‖q‖‖d‖)   →   q · d   when ‖q‖ = ‖d‖ = 1
```

At query time the query is embedded the same way and `index.search` returns the
top-`k` by inner product. The heavy imports (`sentence_transformers`, `faiss`,
`torch`) are **lazy** — they only happen inside `index`/`retrieve`, so the rest
of the package works without the `[dense]` extra installed. Default model:
`all-MiniLM-L6-v2` (384-dim, fast, good quality/size tradeoff).

### 5.3 Hybrid — Reciprocal Rank Fusion (`retrievers/hybrid.py`)

Lexical and dense scores live on completely different scales (BM25 is unbounded;
cosine is in `[-1, 1]`), so you can't just add them. **RRF** sidesteps this by
fusing *ranks*, not scores:

```
RRF(d) = Σ  weightⱼ / (rrf_k + rankⱼ(d))
         j
```

where `rankⱼ(d)` is `d`'s position in retriever `j`'s list (and `d` contributes
nothing from a list it doesn't appear in). Properties:

- **Scale-free** — only positions matter, so heterogeneous retrievers combine
  cleanly. This is *why* hybrid search uses RRF.
- **`rrf_k`** (default 60) damps the influence of top ranks. Larger `rrf_k`
  flattens the curve so being rank-1 vs rank-3 matters less.
- **`weights`** let you bias toward one retriever.

Implementation detail: each component is queried for a **deeper** candidate pool
(`max(k · candidate_multiplier, k)`, default ×5) before fusing, so documents that
sit just outside one retriever's top-`k` still get a chance to win via the other.

> A worked example (this is exactly what `test_hybrid_rrf_fuses_rankings` checks):
> with `rrf_k=60`, list A = `[d1,d2,d3]` and list B = `[d2,d3,d1]`, the scores are
> `d2 = 1/62 + 1/61`, `d1 = 1/61 + 1/63`, `d3 = 1/63 + 1/62` → final order
> `d2 > d1 > d3`. Note a document that is rank-1 *anywhere* tends to beat one
> that is merely consistent — RRF rewards top positions.

### 5.4 Rerank — cross-encoder (`retrievers/reranker.py`)

Two-stage retrieval. A fast `base` retriever proposes `top_n` candidates
(default 50); a HuggingFace **cross-encoder** then scores each `(query,
document)` pair *jointly* and the list is re-sorted, keeping the top-`k`.

- A **bi-encoder** (dense) encodes query and document separately — cheap, you can
  embed the whole corpus once, but it never sees the two texts together.
- A **cross-encoder** feeds query+document through the model together, so it
  models their interaction directly. Far more accurate, but too slow to run over
  a whole corpus — hence the candidate stage. Default model:
  `cross-encoder/ms-marco-MiniLM-L-6-v2`.

This is the classic "retrieve-then-rerank" pattern and usually tops the table on
precision-oriented metrics, at the cost of higher per-query latency (visible in
the `q_ms` column).

---

## 6. Stage 4 — Scoring

### 6.1 Classic IR metrics (`scoring/ir_metrics.py`)

Computed **only when queries carry `relevant` labels**. Every metric takes the
ordered list of retrieved doc-ids, the `relevant` map, and a cutoff `k`, and
returns a value in `[0, 1]`.

| Metric | What it measures | Formula (top-`k`) |
|--------|------------------|-------------------|
| `recall@k` | fraction of all relevant docs that were found | `hits / |relevant|` |
| `precision@k` | fraction of retrieved docs that are relevant | `hits / k` |
| `hit_rate@k` | did *any* relevant doc appear? | `1 if hits>0 else 0` |
| `mrr` | how high the *first* relevant doc sits | `1 / rank_of_first_hit` |
| `map` | precision averaged at each relevant hit | `Σ (precision@hit) / min(|rel|, k)` |
| `ndcg@k` | graded relevance, position-discounted | `DCG / IDCG` |

**nDCG** is the most informative for graded labels. It uses the exponential gain
`2^rel − 1` discounted by `1/log₂(rank+1)`, normalized by the ideal ordering:

```
DCG@k  = Σ (2^relᵢ − 1) / log₂(i + 1)      (i = 1..k)
nDCG@k = DCG@k / IDCG@k                     (IDCG = DCG of the perfect ranking)
```

So a perfect ranking scores 1.0, and putting a highly-relevant doc lower costs
more than demoting a marginally-relevant one.

**The `@k` suffix.** `compute_metric("ndcg@10", ...)` parses the suffix and
overrides the cutoff — that's how the config's `metrics: [ndcg@10, recall@5]`
list can mix cutoffs freely. Dispatch happens through the `_METRIC_FUNCS` table.

### 6.2 LLM-as-judge (`scoring/llm_judge.py`)

This is the part that needs **no ground truth**. For each query, the judge looks
at the top `judge_top_k` retrieved documents and rates each one on the
dimensions you defined.

**Dimensions** (`Dimension`) are your evaluation axes — `name`, `description`,
a `[min_score, max_score]` scale, and a `weight`. `Dimension.normalize` maps a
raw score onto `[0, 1]` so dimensions on different scales can be aggregated:

```
normalized = clamp01( (raw − min_score) / (max_score − min_score) )
```

**The prompt** (`build_prompt`) lists every dimension with its description and
integer range, embeds the query and document, and demands a strict JSON reply:

```
{"relevance": <number>, "specificity": <number>, "rationale": "<one sentence>"}
```

**Parsing** (`parse_response`) is defensive because models are messy: it regex-
extracts the first `{...}` block, `json.loads` it, and for each dimension clamps
the value into range. Anything missing or unparseable **fails closed** to the
minimum score — a judge that returns garbage can never inflate a retriever's
result.

**Backends** all share that prompt/parse logic and only implement `_generate`:

| Backend | How it generates |
|---------|------------------|
| `MockJudge` | No model/network. Scores from lexical token overlap between query and document, spread slightly across dimensions. Deterministic → makes the whole pipeline testable and lets users try the tool before wiring up keys. **Not a real judge.** |
| `AnthropicJudge` | Anthropic Messages API (default Claude Haiku). |
| `OpenAIJudge` | OpenAI Chat Completions. |
| `HFJudge` | Local `transformers` text-generation pipeline. |

`build_judge(provider, **params)` is the factory the config layer calls;
`_JUDGE_BACKENDS` is the registry you extend to add a new one.

---

## 7. Stage 5 — Orchestration & aggregation (`evaluation.py`)

`run_benchmark` ties it together. For **each retriever**:

```
t0 = now()
retriever.index(documents)                 # measured → index_seconds
for query in queries:
    t1 = now()
    retrieved = retriever.retrieve(query.text, top_k)   # measured → q_ms
    if query has qrels:
        for metric in metrics: accumulate compute_metric(metric, retrieved_ids, qrels)
    if judge enabled:
        for doc in retrieved[:judge_top_k]:
            judgment = judge.judge(query, doc, dimensions)
            accumulate normalized per-dimension scores
```

Then it **averages** across queries:

- Each IR metric → mean over all queries.
- Each judge dimension → first averaged over the judged docs *within* a query,
  then averaged over queries (so every query weighs equally regardless of how
  many docs were judged).
- A single `judge_overall` is the **weighted** mean of the normalized
  per-dimension scores (`_weighted_overall`), using each dimension's `weight`.

The result is a `BenchmarkResult` holding one `RetrieverResult` per strategy
(`name`, `metrics`, `judge_scores`, `judge_overall`, `index_seconds`,
`avg_query_ms`) plus run-level metadata (doc/query counts, judge provider, which
metrics/dimensions were active).

Latency (`index_seconds`, `avg_query_ms`) is captured alongside quality so the
table shows the accuracy/speed tradeoff — e.g. reranking usually wins on quality
but costs the most `q_ms`.

---

## 8. Reporting (`report.py`)

One `BenchmarkResult` renders three ways:

- **`render_table`** — a Rich table. It computes, per scoring column, which
  retriever has the max value and bold-greens that cell (only when more than one
  retriever is present), so the winner of each metric is visible at a glance.
- **`to_markdown`** — the same grid as a Markdown table for PRs/reports.
- **`to_dict`** — a JSON-serializable dict (via `dataclasses.asdict`) for
  dashboards or further analysis.

`write_outputs` writes `results.json` / `results.md` to the output directory
when those formats are requested; the table always prints to the terminal.

---

## 9. The CLI (`cli.py`)

A [Typer](https://typer.tiangolo.com/) app with four commands:

| Command | What it does |
|---------|--------------|
| `retrievalbench run -c cfg.yaml [-o dir]` | Load config, run the benchmark (printing progress), render the table, write outputs. |
| `retrievalbench demo` | Build an in-memory config (BM25 + mock judge) and run on the built-in dataset. Zero downloads, zero keys. |
| `retrievalbench init -o cfg.yaml` | Copy the packaged `templates/example.yaml` so you have a config to edit. |
| `retrievalbench version` | Print the version. |

---

## 10. Why it installs and tests offline

The core (`bm25`, all metrics, hybrid fusion, the mock judge, config, CLI,
reporting) is **pure Python**. The expensive pieces are isolated:

- `sentence-transformers` / `faiss` / `torch` → only imported inside
  `DenseRetriever` and `RerankRetriever`, behind the `[dense]` extra.
- `anthropic` / `openai` → only imported inside their judge backends, behind the
  `[anthropic]` / `[openai]` extras.

Each lazy import raises a clear, actionable `ImportError` telling you which extra
to install. The consequence: `pip install -e .` is instant, the full test suite
runs without downloading a single model, and CI stays fast.

---

## 11. Extending the system

**Add a retriever**

1. Subclass `retrievers/base.py:Retriever`, implement `index` and `retrieve`
   (return `ScoredDocument`s; call `assign_ranks` before returning).
2. Register the `type` string in `factory.py:build_retriever`.

**Add a judge backend**

1. Subclass `scoring/llm_judge.py:LLMJudge` and implement `_generate(prompt) ->
   str`. You inherit `build_prompt` + `parse_response` for free.
2. Add it to the `_JUDGE_BACKENDS` registry.

**Add a metric**

1. Write `fn(retrieved, relevant, k) -> float` in `scoring/ir_metrics.py`.
2. Add it to `_METRIC_FUNCS`; `@k` parsing then works automatically.

Because every stage talks through the small shared types and registries, each of
these is a localized change — no edits to the orchestration loop required.

---

## 12. End-to-end trace (concrete)

Running `retrievalbench run -c configs/example.yaml` with two retrievers and a
judge does, in order:

1. `load_config` → validated `BenchmarkConfig`.
2. `_load_data` → `(documents, queries)`; `_has_qrels` → `True`.
3. `build_all_retrievers` → `[BM25Retriever, HybridRetriever([...])]`;
   `build_judge_from_config` → e.g. `MockJudge`; `build_dimensions` →
   `[relevance, specificity, ...]`.
4. For BM25: `index` (timed) → for each query `retrieve(top_k)` (timed) →
   `compute_metric` per metric → `judge.judge` on the top `judge_top_k` docs →
   averages → `RetrieverResult`. Repeat for hybrid.
5. `render_table` prints the comparison (winners highlighted); `write_outputs`
   saves `results.json` and `results.md`.

That's the whole system: declarative config in, comparable quality + latency
numbers out.
