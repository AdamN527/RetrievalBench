# RetrievalBench — In-Depth Explanation

A conceptual, diagram-driven tour of the project: the retrieval problem it
measures, **what each retriever model actually does** (the ML, not just the
code), the **metric definitions** with worked examples, and how the LLM judge
scores quality. For a code-flow walkthrough see
[`HOW_IT_WORKS.md`](HOW_IT_WORKS.md); this document is about the *ideas*.

> Diagrams below use [Mermaid](https://mermaid.js.org/), which renders
> automatically on GitHub.

---

## Table of contents

1. [The problem being measured](#1-the-problem-being-measured)
2. [System architecture](#2-system-architecture)
3. [Lifecycle of a benchmark run](#3-lifecycle-of-a-benchmark-run)
4. [The retriever models](#4-the-retriever-models)
   - [4.1 BM25 — lexical](#41-bm25--lexical-retrieval)
   - [4.2 Dense — semantic](#42-dense--semantic-retrieval)
   - [4.3 Hybrid — RRF fusion](#43-hybrid--reciprocal-rank-fusion)
   - [4.4 Rerank — cross-encoder](#44-rerank--cross-encoder-reranking)
   - [4.5 Side-by-side](#45-side-by-side)
5. [Metric definitions](#5-metric-definitions)
6. [LLM-as-judge](#6-llm-as-judge)
7. [Aggregation: from one doc to one number](#7-aggregation-from-one-doc-to-one-number)

---

## 1. The problem being measured

**Retrieval** = given a query, return the most relevant documents from a corpus,
ranked best-first. It's the "R" in RAG and the core of any search box.

The hard part is that there are two very different notions of "relevant":

```mermaid
flowchart LR
    Q["Query:<br>'how do I shrink my vector index?'"]
    subgraph Lexical["Lexical match (words)"]
        L["finds docs containing<br>'shrink', 'vector', 'index'"]
    end
    subgraph Semantic["Semantic match (meaning)"]
        S["finds docs about<br>'quantization reduces<br>embedding memory'<br>— zero word overlap"]
    end
    Q --> Lexical
    Q --> Semantic
```

- A **lexical** system is precise when the user's words appear verbatim, but
  blind to synonyms and paraphrase (the *vocabulary-mismatch* problem).
- A **semantic** system matches meaning across different words, but can drift
  toward "vibes" and miss exact keyword/identifier matches.

No single strategy wins everywhere, which is exactly why you need to **benchmark
on your own data**. RetrievalBench runs the same queries through four strategies
and scores them two ways:

```mermaid
flowchart TB
    C[(Corpus)] --> R
    Q[Queries] --> R
    R[4 retrieval strategies] --> S1["IR metrics<br>(need labels)"]
    R --> S2["LLM-as-judge<br>(no labels)"]
    S1 --> T[Comparison table]
    S2 --> T
```

---

## 2. System architecture

Each module has one job and they communicate through three tiny shared types.

```mermaid
flowchart TD
    YAML[/"config.yaml"/] --> CFG[config.py<br>pydantic validation]
    CFG --> FAC[factory.py<br>build objects + resolve refs]

    subgraph Retrievers ["retrievers/"]
        BM25[bm25.py]
        DENSE[dense.py]
        HYB[hybrid.py]
        RER[reranker.py]
    end
    subgraph Scoring ["scoring/"]
        IR[ir_metrics.py]
        JUDGE[llm_judge.py]
    end

    FAC --> Retrievers
    FAC --> JUDGE
    CORPUS[corpus.py / datasets.py] --> EVAL
    Retrievers --> EVAL[evaluation.py<br>orchestration + aggregation]
    Scoring --> EVAL
    EVAL --> REP[report.py<br>table / markdown / json]

    TYPES["types.py<br>Document · Query · ScoredDocument"] -.shared.-> Retrievers
    TYPES -.shared.-> Scoring
    TYPES -.shared.-> EVAL
```

The three shared types:

```mermaid
classDiagram
    class Document {
        +str id
        +str text
        +dict metadata
    }
    class Query {
        +str id
        +str text
        +dict relevant
    }
    class ScoredDocument {
        +Document document
        +float score
        +int rank
    }
    ScoredDocument --> Document
```

---

## 3. Lifecycle of a benchmark run

`evaluation.py:run_benchmark` is a **triple nested loop**: for each retriever,
for each query, for each judged document.

```mermaid
sequenceDiagram
    participant CLI
    participant Eval as run_benchmark
    participant R as Retriever
    participant IR as ir_metrics
    participant J as LLM judge

    CLI->>Eval: run_benchmark(config)
    Eval->>Eval: load corpus + queries
    Eval->>Eval: build retrievers + judge (factory)
    loop each retriever
        Eval->>R: index(documents)   [timed -> index_s]
        loop each query
            Eval->>R: retrieve(query, top_k)  [timed -> q_ms]
            R-->>Eval: ranked ScoredDocuments
            opt query has ground-truth labels
                Eval->>IR: compute_metric(...) per metric
                IR-->>Eval: score in [0,1]
            end
            opt judge enabled
                loop top judge_top_k docs
                    Eval->>J: judge(query, doc, dimensions)
                    J-->>Eval: per-dimension scores
                end
            end
        end
        Eval->>Eval: average over queries -> RetrieverResult
    end
    Eval-->>CLI: BenchmarkResult
```

Two independent switches control scoring:

- **IR metrics** run only if some query carries a `relevant` map (ground truth).
- **The judge** runs only if `judge.enabled` and dimensions are configured.

You can use either, both, or (for a pure latency comparison) neither.

---

## 4. The retriever models

All four implement the same interface — `index(documents)` then
`retrieve(query, k) -> [ScoredDocument]` — so the engine treats them
identically. What differs is *how they decide relevance*.

### 4.1 BM25 — lexical retrieval

**Idea.** BM25 ("Best Matching 25") is the modern refinement of TF-IDF and the
default ranker in classic search engines. It scores a document by **how often
the query's words appear in it**, with two corrections:

1. **Rare words count more.** A query word that appears in few documents (high
   *inverse document frequency*) is more discriminating than a common one.
2. **Diminishing returns + length fairness.** The 10th occurrence of a word adds
   less than the 2nd (*saturation*), and long documents don't get an unfair
   advantage just for being long (*length normalization*).

```mermaid
flowchart LR
    subgraph IndexTime ["Index time"]
        D[Documents] --> TOK[tokenize<br>lowercase words]
        TOK --> INV["inverted index<br>term -> docs + freqs"]
    end
    subgraph QueryTime ["Query time"]
        Q[Query] --> QTOK[tokenize]
        QTOK --> SCORE["score each doc:<br>sum over query terms"]
        INV --> SCORE
        SCORE --> RANK[sort desc -> top-k]
    end
```

**The formula** (what `rank_bm25` computes):

```
                     f(qᵢ, D) · (k₁ + 1)
score(D,Q) = Σ IDF(qᵢ) · ───────────────────────────────────
            qᵢ∈Q          f(qᵢ, D) + k₁ · (1 − b + b · |D|/avgdl)
```

| Symbol | Meaning |
|--------|---------|
| `f(qᵢ, D)` | how many times query term `qᵢ` occurs in document `D` |
| `IDF(qᵢ)` | inverse document frequency — rarer term ⇒ higher weight |
| `|D| / avgdl` | this doc's length vs. the corpus average |
| **`k₁`** (≈1.5) | term-frequency **saturation**; higher ⇒ repeats keep mattering longer |
| **`b`** (0.75) | length **normalization**; `b=0` ignores length, `b=1` fully normalizes |

**Strengths:** fast, no training, no GPU, unbeatable on exact keywords, codes,
names, IDs. **Weakness:** zero understanding of synonyms — a query and a doc that
mean the same thing in different words score ~0. The only retriever that needs no
ML stack.

---

### 4.2 Dense — semantic retrieval

**Idea.** A neural **bi-encoder** (a HuggingFace `sentence-transformers` model)
maps each piece of text to a fixed-length vector (an *embedding*) such that texts
with similar *meaning* land near each other in vector space. Retrieval becomes
**nearest-neighbor search** in that space.

```mermaid
flowchart LR
    subgraph IndexTime ["Index time"]
        D[Documents] --> EMB1[embed each doc]
        EMB1 --> NORM1[L2-normalize]
        NORM1 --> FAISS[(FAISS index<br>IndexFlatIP)]
    end
    subgraph QueryTime ["Query time"]
        Q[Query] --> EMB2[embed query]
        EMB2 --> NORM2[L2-normalize]
        NORM2 --> SRCH[search FAISS]
        FAISS --> SRCH
        SRCH --> RANK[top-k by similarity]
    end
```

**Why FAISS + inner product = cosine.** Similarity between two embeddings is
**cosine similarity** — the angle between them, ignoring length:

```
cos(q, d) = (q · d) / (‖q‖ · ‖d‖)
```

If we L2-normalize every vector first (`‖q‖ = ‖d‖ = 1`), this reduces to just the
**inner product** `q · d`. So we normalize at index time and use a FAISS
inner-product index (`IndexFlatIP`) — the index returns cosine ranking directly,
fast. [FAISS](https://github.com/facebookresearch/faiss) is Meta's library for
exactly this kind of large-scale vector search.

```mermaid
flowchart LR
    Q(("query")) -.small angle = similar.-> A(("doc A"))
    Q -.large angle = different.-> B(("doc B"))
```

**Strengths:** matches paraphrase and synonyms, handles the vocabulary-mismatch
problem BM25 can't. **Weaknesses:** needs an embedding model (the `[dense]`
extra), can miss exact tokens, and the query and document are embedded
*separately* — the model never compares them directly (that limitation is what
the reranker fixes). Default model: `all-MiniLM-L6-v2` (384-dim, fast, solid).

---

### 4.3 Hybrid — Reciprocal Rank Fusion

**Idea.** Lexical and semantic retrieval make *different* mistakes, so combining
them is more robust than either alone. But you can't add their scores: BM25
scores are unbounded, cosine is in `[-1, 1]`. **Reciprocal Rank Fusion (RRF)**
solves this by fusing **ranks instead of scores** — completely scale-free.

```mermaid
flowchart TB
    Q[Query] --> A[BM25<br>ranked list]
    Q --> B[Dense<br>ranked list]
    A --> F{{"RRF fusion<br>sum of 1/(rrf_k + rank)"}}
    B --> F
    F --> O[single fused ranking]
```

**The formula:**

```
RRF(d) = Σ  weightⱼ / (rrf_k + rankⱼ(d))
         j
```

A document collects a contribution from each list it appears in, worth more the
higher it ranks. `rrf_k` (default 60) damps the top — it controls how much being
rank-1 beats rank-5. `weights` let you favor one retriever.

**Worked example** (`rrf_k=60`), this is what `test_hybrid_rrf_fuses_rankings`
verifies:

| doc | rank in A | rank in B | RRF score | result |
|-----|-----------|-----------|-----------|--------|
| d2 | 2 | 1 | 1/62 + 1/61 = **0.03252** | 🥇 1st |
| d1 | 1 | 3 | 1/61 + 1/63 = 0.03227 | 🥈 2nd |
| d3 | 3 | 2 | 1/63 + 1/62 = 0.03200 | 🥉 3rd |

Notice `d2` wins by being rank-1 *somewhere* plus a strong rank-2 — RRF rewards
appearing near the top of *any* list more than being mediocre in both.

> Implementation detail: each component is queried for a deeper candidate pool
> (`k × candidate_multiplier`, default ×5) before fusing, so a doc just outside
> one retriever's top-k can still win via the other.

---

### 4.4 Rerank — cross-encoder reranking

**Idea — bi-encoder vs. cross-encoder.** The dense retriever is a *bi-encoder*:
it embeds query and document **separately**, so it can pre-compute all document
vectors and search fast — but it never looks at the pair together. A
**cross-encoder** feeds *query + document jointly* through the model and outputs
a single relevance score, modeling their interaction directly. Far more
accurate, but it must run the model once **per (query, doc) pair**, so it's too
slow to score a whole corpus.

```mermaid
flowchart LR
    subgraph BiEnc ["Bi-encoder (dense)"]
        q1[query] --> e1[encoder] --> v1["vec q"]
        d1[doc] --> e2[encoder] --> v2["vec d"]
        v1 --> sim["cosine(q,d)"]
        v2 --> sim
    end
    subgraph CrossEnc ["Cross-encoder (rerank)"]
        qd["query + doc together"] --> ce[encoder] --> sc["relevance score"]
    end
```

**The fix — two-stage retrieval.** Use a cheap retriever to propose candidates,
then spend the expensive cross-encoder only on those:

```mermaid
flowchart LR
    Q[Query] --> BASE["Stage 1: base retriever<br>(e.g. BM25) -> top_n candidates"]
    BASE --> CE["Stage 2: cross-encoder<br>scores each (query, doc) pair"]
    CE --> SORT[re-sort -> top-k]
```

This is the classic **retrieve-then-rerank** pattern. It usually tops the table
on precision-oriented metrics, at the cost of the highest per-query latency
(watch the `q_ms` column). `top_n` (default 50) trades quality for speed: more
candidates = better recall into the reranker, but more model calls. Default
model: `cross-encoder/ms-marco-MiniLM-L-6-v2`.

---

### 4.5 Side-by-side

```mermaid
quadrantChart
    title Quality vs. speed (typical)
    x-axis "Faster" --> "Slower"
    y-axis "Lower quality" --> "Higher quality"
    quadrant-1 "best quality"
    quadrant-2 "fast + good"
    quadrant-3 "baseline"
    quadrant-4 "slow"
    BM25: [0.15, 0.35]
    Dense: [0.45, 0.6]
    Hybrid: [0.55, 0.72]
    Rerank: [0.85, 0.85]
```

| Strategy | Matches on | Needs ML stack | Speed | Best when |
|----------|-----------|:---:|:---:|-----------|
| **BM25** | exact words | ✗ | ⚡⚡⚡ | keywords, codes, names; strong baseline |
| **Dense** | meaning | ✓ | ⚡⚡ | paraphrase, synonyms, NL questions |
| **Hybrid** | both | ✓ | ⚡⚡ | general-purpose; robust default |
| **Rerank** | deep pair interaction | ✓ | ⚡ | precision-critical; small candidate set |

---

## 5. Metric definitions

Two families. **IR metrics** need ground-truth labels and measure *ranking
correctness*; the **LLM judge** (next section) needs no labels and measures
*content quality*. Every IR metric takes the retrieved doc-ids (best-first), the
`relevant` map, and a cutoff `k`, and returns a value in `[0, 1]`.

All examples below use this fixed scenario (verified against the code):

```
ground-truth relevant = { A:2, B:1, C:1 }     (grade 2 = highly relevant, 1 = relevant)
retrieved ranking @5  = [ A, X, B, Y, C ]     (X, Y are not relevant)
```

```mermaid
flowchart LR
    R1["1 ✅ A"] --> R2["2 ❌ X"] --> R3["3 ✅ B"] --> R4["4 ❌ Y"] --> R5["5 ✅ C"]
```

### Precision@k — *of what I returned, how much was relevant?*
```
precision@k = (relevant docs in top-k) / k
```
3 of the top 5 are relevant → **3/5 = 0.60**. Punishes returning junk.

### Recall@k — *of all relevant docs, how many did I find?*
```
recall@k = (relevant docs in top-k) / (total relevant docs)
```
Found all 3 of 3 → **3/3 = 1.0**. Punishes missing relevant docs.

### Hit-rate@k — *did I find anything useful at all?*
```
hit_rate@k = 1 if any relevant doc is in top-k, else 0
```
Yes → **1.0**. A coarse "did retrieval completely fail?" check.

### MRR — Mean Reciprocal Rank — *how high is the first good result?*
```
RR = 1 / (rank of first relevant doc)        MRR = mean of RR over all queries
```
First relevant (A) is at rank 1 → **1/1 = 1.0**. Cares only about the first hit —
ideal when users want one good answer (Q&A, "I'm feeling lucky").

### MAP — Mean Average Precision — *good results AND good ordering, overall.*
Average Precision = mean of `precision@rank` measured **at each relevant hit**:
```
        precision at each relevant position
AP = ───────────────────────────────────────
              min(#relevant, k)
```
Hits at ranks 1, 3, 5 → precisions `1/1, 2/3, 3/5`:
```
AP = (1.0 + 0.667 + 0.600) / 3 = 0.756
```
Rewards packing relevant docs early across the whole list.

### nDCG@k — Normalized Discounted Cumulative Gain — *the gold standard for graded relevance.*

Two ingredients:
- **Gain** uses the grade: a doc with grade `rel` is worth `2^rel − 1`
  (so grade-2 is worth 3, grade-1 is worth 1 — highly-relevant docs matter much more).
- **Discount** by position: a doc at rank `i` is divided by `log₂(i + 1)`
  (so the same doc lower down contributes less).

```
DCG@k  = Σ (2^relᵢ − 1) / log₂(i + 1)        (i = 1 … k)
IDCG@k = DCG of the perfect ranking (all relevant docs sorted by grade first)
nDCG@k = DCG@k / IDCG@k                       (1.0 = ideal ordering)
```

Worked through our example:
```
gains by rank: A→3,  X→0,  B→1,  Y→0,  C→1
DCG  = 3/log2(2) + 0 + 1/log2(4) + 0 + 1/log2(6)
     = 3/1       + 0 + 1/2       + 0 + 1/2.585  = 3.887
ideal order = [A(3), B(1), C(1)]
IDCG = 3/log2(2) + 1/log2(3) + 1/log2(4) = 3 + 0.631 + 0.5 = 4.131
nDCG = 3.887 / 4.131 = 0.941
```

It's `< 1.0` because B and C sit at ranks 3 and 5 instead of 2 and 3. nDCG is the
most informative single number when you have **graded** labels and care about
exact ordering near the top.

**Choosing a metric:**

```mermaid
flowchart TD
    A{Graded labels?} -- yes --> NDCG[nDCG]
    A -- no --> B{One answer or many?}
    B -- one good answer --> MRR[MRR / hit-rate]
    B -- need them all --> RECALL[recall]
    B -- balance of both --> MAP[MAP]
```

The `@k` suffix is parsed at runtime (`compute_metric("ndcg@10", …)`), so a
config can freely mix cutoffs: `metrics: [ndcg@10, recall@20, mrr]`.

---

## 6. LLM-as-judge

The catch with IR metrics: they need hand-labeled `relevant` sets, which most
real corpora don't have. The **LLM judge** scores quality *without* labels by
asking a language model to rate each retrieved document.

```mermaid
flowchart LR
    Q[Query] --> P[build_prompt]
    D[Retrieved doc] --> P
    DIM[Your dimensions<br>+ descriptions + scales] --> P
    P --> M["LLM backend<br>mock / anthropic / openai / hf"]
    M --> J["JSON reply"]
    J --> PARSE["parse_response<br>extract, clamp, fail-closed"]
    PARSE --> N["normalize each score to 0..1"]
```

**Dimensions are yours to define.** Each has a name, a description (which goes
into the prompt), a `[min, max]` scale, and a `weight`. Typical axes:

| Dimension | Asks the model… |
|-----------|-----------------|
| relevance | Does this document actually answer the query? |
| specificity | Is it precise and on-topic, not vague/generic? |
| faithfulness | Are its claims self-consistent and trustworthy? |

**Normalization** puts every dimension on a common `[0, 1]` scale so they can be
combined: `normalized = (raw − min) / (max − min)`, clamped.

**Robust parsing.** Models return messy text, so `parse_response` regex-extracts
the first `{…}` block, JSON-parses it, clamps each value into range, and **fails
closed** — anything missing or unparseable becomes the *minimum* score, so a
broken reply can never inflate a result.

**Pluggable backends** (all share the prompt + parser, differing only in
`_generate`):

```mermaid
classDiagram
    class LLMJudge {
        <<abstract>>
        +judge(query, doc, dims) Judgment
        #_generate(prompt) str
    }
    LLMJudge <|-- MockJudge
    LLMJudge <|-- AnthropicJudge
    LLMJudge <|-- OpenAIJudge
    LLMJudge <|-- HFJudge
```

- **MockJudge** — no model/network; scores from lexical overlap. Deterministic,
  so tests/CI/demos run offline. *Not a real judge* — it's a stand-in.
- **AnthropicJudge / OpenAIJudge** — hosted APIs (default Claude Haiku / GPT-4o-mini).
- **HFJudge** — a local `transformers` generation model.

---

## 7. Aggregation: from one doc to one number

A single judge call rates one document. The table shows one number per
retriever, so scores roll up in well-defined steps:

```mermaid
flowchart TD
    A["judge one doc<br>raw per-dimension scores"] --> B["normalize each to 0..1"]
    B --> C["mean over the judge_top_k docs<br>= this query's per-dimension score"]
    C --> D["mean over all queries<br>= retriever's per-dimension score"]
    D --> E["weighted mean across dimensions<br>= judge_overall"]
```

`judge_overall` is the weighted mean of the normalized per-dimension scores:

```
                Σ  weightⱼ · scoreⱼ
judge_overall = ───────────────────
                     Σ weightⱼ
```

IR metrics aggregate more simply — each metric is just averaged over all queries.
Latency is captured alongside quality (`index_seconds`, `avg_query_ms`) so the
final table shows the **accuracy/speed tradeoff** in one view, and `report.py`
bold-greens the winning retriever in each column.

```mermaid
flowchart LR
    subgraph FinalRow ["Final row per retriever"]
        M1[nDCG] --- M2[recall] --- M3[MRR] --- J1[judge:relevance] --- J2[judge:overall] --- L1[index_s] --- L2[q_ms]
    end
```

---

### See also
- [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md) — code-level flow and file-by-file reference
- [`README.md`](../README.md) — install, quickstart, config reference
- [`configs/example.yaml`](../configs/example.yaml) — a fully-commented config
