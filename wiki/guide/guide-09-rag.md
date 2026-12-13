---
title: "Part 9 — Retrieval-Augmented Generation (RAG)"
aliases: []
tags: [guide, rag, retrieval]
related: ["[[agentic-rag]]", "[[bm25-and-sparse-retrieval]]", "[[chunking-strategies]]", "[[hybrid-search]]", "[[query-rewriting]]", "[[rag-evaluation]]", "[[rag-systems]]", "[[reranking]]", "[[vector-databases]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 9 — Retrieval-Augmented Generation (RAG)

> **⏱ ~5 min read** · **Practice:** [Retrieval and RAG (43 Qs)](practice/practice-05-rag-retrieval.md) · [Embeddings and Vector Search (26 Qs)](practice/practice-06-embeddings-vector-search.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-9-1"></a>
## 9.1 Why RAG

Grounds answers in external, up-to-date, private, citable data without retraining. Reduces (does not eliminate) hallucination. Supports access control and data deletion.

<!-- crosslink:start -->
**Deep dives:** [[rag-systems]]
<!-- crosslink:end -->

<a id="sec-9-2"></a>
## 9.2 Reference architecture

```
INGESTION (offline)
  sources → parse (PDF/HTML/tables/OCR) → clean → chunk → enrich metadata
          → embed → index (vector + keyword) ; keep doc IDs, ACLs, versions

QUERY (online)
  user query → (rewrite / expand / decompose / route)
             → hybrid retrieve (dense + BM25) → filter by metadata/ACL
             → rerank (cross-encoder) → select top-k, dedupe, order
             → prompt LLM with context + citation instructions
             → answer + citations → guardrails → log for eval
```

<!-- crosslink:start -->
**Deep dives:** [[rag-systems]]
<!-- crosslink:end -->

<a id="sec-9-3"></a>
## 9.3 Ingestion and chunking

- **Parsing is often the biggest quality lever**: tables, multi-column PDFs, headers/footers, scanned docs (OCR or vision-language models), slides, code.
- **Chunking strategies**:
  - Fixed-size with overlap (e.g. 300–800 tokens, 10–20% overlap): simple baseline.
  - Recursive / structure-aware (split on headings → paragraphs → sentences).
  - Semantic chunking (split where embedding similarity drops).
  - Document-specific (code by function/class; tables kept whole; Q&A pairs).
- **Trade-off**: small chunks → precise retrieval, lost context. Large chunks → more context, diluted embeddings, more tokens.
- **Context-preserving tricks**:
  - *Parent-document / small-to-big*: retrieve small chunks, return the larger parent section.
  - *Contextual chunk headers*: prepend document title and section path to each chunk.
  - *Contextual retrieval*: use an LLM to write a short context blurb per chunk before embedding (improves recall notably).
  - *Late chunking*: embed the whole document with a long-context embedder, then pool per chunk.
- **Metadata**: source, date, author, section, product, language, ACL → enables filtering and freshness ranking.

<!-- crosslink:start -->
**Deep dives:** [[chunking-strategies]]
<!-- crosslink:end -->

<a id="sec-9-4"></a>
## 9.4 Retrieval

### Dense vs sparse

| | Dense (embeddings) | Sparse (BM25 / SPLADE) |
|---|---|---|
| Strength | Semantics, paraphrase | Exact terms: IDs, names, codes, rare jargon |
| Weakness | Exact matches, out-of-domain | Synonyms |

**Hybrid search** combines both; **Reciprocal Rank Fusion** is the common merge:
$$\text{RRF}(d) = \sum_{r \in \text{retrievers}} \frac{1}{k + \text{rank}_r(d)},\quad k \approx 60$$

**BM25** (for reference): $\sum_{t\in q} \text{IDF}(t)\cdot\frac{f(t,d)(k_1+1)}{f(t,d) + k_1(1-b+b\frac{|d|}{\text{avgdl}})}$, typical $k_1 \in [1.2, 2]$, $b = 0.75$.

### Approximate nearest neighbor (ANN) indexes

| Index | Idea | Trade-offs |
|---|---|---|
| Flat | Exact brute force | Perfect recall, $O(N)$ |
| **HNSW** | Multi-layer proximity graph; greedy search from top layer down | High recall, fast; memory-heavy; params `M`, `efConstruction`, `efSearch` |
| **IVF** | k-means clusters; search `nprobe` nearest clusters | Lower memory; recall depends on `nprobe` |
| **PQ** | Split vector into sub-vectors, quantize each to a codebook | Huge compression; lossy; often IVF-PQ |
| ScaNN / DiskANN | Anisotropic quantization / SSD-resident graph | Large scale |

**Vector stores**: FAISS (library), pgvector (Postgres), Elasticsearch/OpenSearch, and dedicated DBs (Pinecone, Weaviate, Qdrant, Milvus, Chroma). Choose by scale, filtering needs, hybrid support, ops model, and existing stack.

### Query-side techniques

- **Query rewriting**: resolve pronouns from chat history, fix typos, expand acronyms.
- **Multi-query / decomposition**: split complex questions into sub-queries, retrieve for each.
- **HyDE**: generate a hypothetical answer, embed *it* to search (answer-to-answer similarity).
- **Routing**: send to the right index/tool (SQL for numbers, vector DB for docs, web for fresh info).
- **Metadata filtering** extracted from the query (dates, product names).

### Reranking

Retrieve wide (top 50–100), rerank with a **cross-encoder** (or an LLM reranker) to top 3–10. Usually the cheapest big quality gain after fixing parsing.

<!-- crosslink:start -->
**Deep dives:** [[bm25-and-sparse-retrieval]] · [[hybrid-search]] · [[query-rewriting]] · [[reranking]] · [[vector-databases]]
<!-- crosslink:end -->

<a id="sec-9-5"></a>
## 9.5 Generation

- Instruct: answer only from context; cite chunk IDs; say "not found" when context is insufficient.
- Order chunks by relevance; put the most relevant at the beginning or end (lost-in-the-middle).
- Deduplicate near-identical chunks; respect the token budget.
- For long or many documents: map-reduce summarization or iterative refinement.

<!-- crosslink:start -->
**Deep dives:** [[rag-systems]]
<!-- crosslink:end -->

<a id="sec-9-6"></a>
## 9.6 Advanced RAG patterns

| Pattern | What it adds |
|---|---|
| **Agentic RAG** | LLM decides when/what to retrieve, iterates, uses multiple tools |
| Self-RAG | Model emits reflection tokens to decide retrieval and critique relevance |
| Corrective RAG (CRAG) | Grade retrieved docs; fall back to web search if poor |
| **GraphRAG** | Build an entity/relationship graph + community summaries; good for global "what are the themes" questions and multi-hop |
| Multi-modal RAG | Index images, tables, charts (VLM captions or multimodal embeddings like ColPali) |
| Text-to-SQL | For structured data; validate SQL, restrict to read-only views |
| Long-context vs RAG | Long context is simpler for small corpora; RAG wins on cost, latency, freshness, access control, and scale. Often combined |

<!-- crosslink:start -->
**Deep dives:** [[agentic-rag]]
<!-- crosslink:end -->

<a id="sec-9-7"></a>
## 9.7 Evaluating RAG

Evaluate **retrieval** and **generation** separately, then end-to-end.

**Retrieval metrics** (need labeled relevant chunks):
- Recall@k (did we fetch the needed evidence?), Precision@k
- MRR (rank of first relevant), nDCG (graded relevance with position discount)
- Hit rate

**Generation metrics** (RAGAS-style, often LLM-judged):
- **Faithfulness / groundedness**: every claim supported by retrieved context
- **Answer relevance**: answers the actual question
- **Context precision / recall**: retrieved context is relevant / sufficient
- Citation accuracy; correctness against reference answers

**Building the eval set**: real user queries (best), SME-written Q&A, LLM-synthesized questions from chunks (then human-filtered). Include unanswerable questions, multi-hop questions, and questions needing exact identifiers.

<!-- crosslink:start -->
**Deep dives:** [[rag-evaluation]]
<!-- crosslink:end -->

<a id="sec-9-8"></a>
## 9.8 Common RAG failure modes and fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| Right doc exists, not retrieved | Chunking split the answer; vocabulary mismatch | Better chunking, hybrid search, query rewriting, contextual retrieval |
| Retrieved but answer wrong | Too much noise, lost-in-the-middle | Rerank, fewer/better chunks, ordering |
| Confident answer with no support | Model ignoring context | Stronger grounding instructions, citation requirement, faithfulness check |
| Outdated answer | Stale index, no recency signal | Incremental re-indexing, date metadata, freshness boost |
| Tables/numbers wrong | Parsing lost structure | Table-aware parsing, store tables as Markdown/HTML, text-to-SQL |
| Data leak across users | No ACL enforcement | Filter by permissions **at retrieval time**, not in the prompt |

---

[← Part 8](guide-08-prompt-context-engineering.md) · [Guide Hub](index.md) · [Part 10 →](guide-10-agents.md)
