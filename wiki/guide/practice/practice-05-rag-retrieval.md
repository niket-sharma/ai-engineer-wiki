---
title: "Practice 20.5 — Retrieval and RAG"
aliases: []
tags: [guide, practice, rag]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Practice 20.5 — Retrieval and RAG

> **🎯 43 practice questions** · Answer out loud before clicking **Show answer** · **Review theory:** [Part 9: Retrieval-Augmented Generation (RAG)](../guide-09-rag.md)

<a id="q-1"></a>
**1. What problem does retrieval-augmented generation solve?**

<details class="qa-answer">
<summary>Show answer</summary>

Retrieving relevant documents at query time and putting them in the prompt so the model answers from them. It provides fresh, private and citable knowledge without retraining, reduces hallucination, supports access control, and makes deletion and updates easy. (see [Part 9](../guide-09-rag.md))

</details>

<a id="q-2"></a>
**2. Sketch the architecture of a minimal RAG system.**

<details class="qa-answer">
<summary>Show answer</summary>

Offline: load documents → parse → chunk → embed → store in a vector index with metadata. Online: embed the query → retrieve top-k similar chunks → build a prompt with the chunks and question → LLM generates an answer with citations. (see [9.2](../guide-09-rag.md#sec-9-2))

</details>

<a id="q-3"></a>
**3. List the components of a RAG pipeline from ingestion to answer.**

<details class="qa-answer">
<summary>Show answer</summary>

Document loaders and parsers, chunker, embedding model, vector store (plus keyword index for hybrid), retriever (filters, top-k), reranker, prompt builder, LLM, citation/post-processing and guardrails, and evaluation and monitoring.

</details>

<a id="q-4"></a>
**4. How do you choose a chunking strategy and chunk size?**

<details class="qa-answer">
<summary>Show answer</summary>

Fixed-size with overlap, recursive (split on headings → paragraphs → sentences), semantic (split where embedding similarity drops), document-aware (code by function, tables whole) and parent-child. Choose empirically: start around 300–800 tokens with 10–20% overlap, then tune on retrieval recall@k and answer quality for your documents and query types. Small chunks are precise but lose context; large chunks dilute embeddings and cost tokens. (see [9.3](../guide-09-rag.md#sec-9-3))

</details>

<a id="q-5"></a>
**5. Compare fixed-size, recursive and semantic chunking.**

<details class="qa-answer">
<summary>Show answer</summary>

*Fixed-size*: simple, fast, predictable; cuts mid-sentence or mid-idea. *Recursive*: splits on natural separators in priority order until under the size limit; keeps structure; a solid default. *Semantic*: embeds sentences and starts a new chunk when similarity drops; topic-coherent chunks but slower and variable in size, and gains over recursive are often modest.

</details>

<a id="q-6"></a>
**6. What is contextual retrieval, and why does it help?**

<details class="qa-answer">
<summary>Show answer</summary>

An Anthropic technique: before embedding, an LLM writes a short blurb situating each chunk in its document ("This chunk is from ACME's Q2 2023 10-K, discussing revenue…") and prepends it. Applied to both embeddings and BM25 indexes, it fixes chunks that lose meaning out of context; Anthropic reported large reductions in retrieval failures, more with reranking. Prompt caching keeps the cost manageable.

</details>

<a id="q-7"></a>
**7. How does an embedding model turn a passage into a vector?**

<details class="qa-answer">
<summary>Show answer</summary>

Transformer encoders (or decoder-based embedders) that map text to a fixed-length vector. Tokens pass through the model, then are pooled (mean, CLS or last token) and usually normalized. They're trained contrastively so related texts land close together. (see [3.2](../guide-03-tokenization-embeddings.md#sec-3-2))

</details>

<a id="q-8"></a>
**8. What criteria do you use to pick an embedding model for RAG?**

<details class="qa-answer">
<summary>Show answer</summary>

Shortlist from MTEB (retrieval scores), then evaluate on your own queries and documents with recall@k. Consider language coverage, domain fit, max input length, dimensionality and storage, latency and cost, hosting constraints (API vs self-hosted), and Matryoshka or quantization support.

</details>

<a id="q-9"></a>
**9. What makes a RAG system agentic?**

<details class="qa-answer">
<summary>Show answer</summary>

The LLM controls retrieval as a tool: it decides whether to retrieve, writes and rewrites queries, picks sources (vector DB, SQL, web), reads results, and iterates until it has enough evidence. It handles multi-hop and ambiguous questions better than one-shot retrieval, at higher latency and cost. (see [9.6](../guide-09-rag.md#sec-9-6))

</details>

<a id="q-10"></a>
**10. How does BM25 score documents?**

<details class="qa-answer">
<summary>Show answer</summary>

A sparse lexical ranking function. Score = Σ over query terms of IDF(term) × a saturating term-frequency factor normalized by document length (parameters k₁ ≈ 1.2–2 for saturation, b ≈ 0.75 for length normalization). Excellent for exact terms, IDs and rare words; misses synonyms. (see [9.4](../guide-09-rag.md#sec-9-4))

</details>

<a id="q-11"></a>
**11. Why combine keyword search with vector search?**

<details class="qa-answer">
<summary>Show answer</summary>

Running dense (embedding) and sparse (BM25) retrieval and fusing the results, often with Reciprocal Rank Fusion. Dense handles paraphrase; sparse handles exact matches like product codes, names and error messages. Together they're more robust than either alone.

</details>

<a id="q-12"></a>
**12. Why add a reranking stage after retrieval?**

<details class="qa-answer">
<summary>Show answer</summary>

A second stage that rescores a broad candidate set (top 50–100) with a more accurate but slower model, typically a cross-encoder that reads the query and document together, and keeps the top few. It usually gives the biggest quality gain per unit of effort after fixing parsing and chunking.

</details>

<a id="q-13"></a>
**13. How does ColBERT's late-interaction scoring work?**

<details class="qa-answer">
<summary>Show answer</summary>

ColBERT stores one embedding *per token* of each document. At query time each query token finds its maximum similarity to any document token (MaxSim), and these maxima are summed into the score. It captures fine-grained matching closer to a cross-encoder while document embeddings are still precomputed. Cost: much larger indexes (compression schemes like PLAID help).

</details>

<a id="q-14"></a>
**14. Compare cross-encoder, late-interaction and LLM-based rerankers.**

<details class="qa-answer">
<summary>Show answer</summary>

*Cross-encoder*: joint encoding of query+doc, highly accurate, cost scales with candidates (fine for ~100). *ColBERT*: late interaction, precomputable, faster, slightly less accurate, big storage. *LLM rerankers* (pointwise, pairwise or listwise prompting): best at nuanced relevance and instructions, but slow and expensive; use on small candidate sets or distill into a cross-encoder.

</details>

<a id="q-15"></a>
**15. How would you answer questions that need evidence from several documents?**

<details class="qa-answer">
<summary>Show answer</summary>

Decompose the question into sub-questions; retrieve iteratively, using facts from the first hop to form the next query; use agentic RAG loops; build knowledge graphs for entity links (GraphRAG); increase k with reranking; and ask the model to reason over evidence from several sources with citations for each step.

</details>

<a id="q-16"></a>
**16. How does lost-in-the-middle affect RAG prompts?**

<details class="qa-answer">
<summary>Show answer</summary>

When many chunks are stuffed into the prompt, the model under-uses chunks in the middle. Fix by reranking and sending fewer chunks, placing the most relevant at the start or end, and deduplicating.

</details>

<a id="q-17"></a>
**17. How do you measure RAG quality? Define faithfulness, relevance, context precision and context recall.**

<details class="qa-answer">
<summary>Show answer</summary>

Evaluate retrieval and generation separately. *Faithfulness*: every claim in the answer is supported by the retrieved context. *Answer relevance*: the answer addresses the question. *Context precision*: how much of the retrieved context is relevant (and ranked high). *Context recall*: whether the retrieved context contains everything needed for the reference answer. Also measure retrieval recall@k/MRR/nDCG with labeled evidence, plus end-to-end correctness. (see [9.7](../guide-09-rag.md#sec-9-7))

</details>

<a id="q-18"></a>
**18. How does Self-RAG decide when to retrieve?**

<details class="qa-answer">
<summary>Show answer</summary>

Self-RAG fine-tunes a model to emit special reflection tokens: whether retrieval is needed, whether each retrieved passage is relevant, whether its output is supported, and how useful the answer is. At inference it retrieves only when it predicts "retrieve", generates candidates per passage, and uses its own critique tokens to pick the best.

</details>

<a id="q-19"></a>
**19. What is GraphRAG, and when is it worth building?**

<details class="qa-answer">
<summary>Show answer</summary>

Microsoft's approach: use an LLM to extract entities and relationships into a knowledge graph, cluster it into communities, and pre-generate community summaries. Queries are answered locally (entity neighborhoods) or globally (map-reduce over community summaries). Use it for corpus-wide questions ("main themes across these reports") and multi-hop relational questions; it's costly to build and update.

</details>

<a id="q-20"></a>
**20. What is vectorless RAG?**

<details class="qa-answer">
<summary>Show answer</summary>

Retrieval without embeddings: the LLM navigates the document's structure, e.g. a table-of-contents tree with section summaries, reading summaries and descending to the relevant sections ("search by reading"), then answering from the full text with section citations. Related vectorless methods include keyword search, text-to-SQL over structured data, and agentic file search (how coding agents explore repos with grep and file reads). Good for long structured documents where chunking breaks logic; slower and costlier per query.

</details>

<a id="q-21"></a>
**21. How do you bring tables and SQL databases into a RAG system?**

<details class="qa-answer">
<summary>Show answer</summary>

For databases: text-to-SQL with schema descriptions, example queries, read-only views and query validation. For tables in documents: parse them with layout-aware tools, keep them whole as Markdown/HTML, add a summary for embedding, and keep row/column headers. Route numeric and aggregation questions to SQL rather than vector search.

</details>

<a id="q-22"></a>
**22. What are the usual ways RAG fails, and how do you debug them?**

<details class="qa-answer">
<summary>Show answer</summary>

Bad parsing, poor chunk boundaries, vocabulary mismatch, wrong top-k, noisy context, model ignoring context, stale index, and missing ACL filters. Debug stage by stage: for a failing query, check whether the answer exists in the corpus, whether it was parsed correctly, whether it was retrieved (and at what rank), whether it survived reranking, and whether the model used it. (see [9.8](../guide-09-rag.md#sec-9-8))

</details>

<a id="q-23"></a>
**23. How do you keep a RAG index fresh as documents change?**

<details class="qa-answer">
<summary>Show answer</summary>

Incremental ingestion via change feeds or webhooks; stable document IDs so updated docs replace old chunks (upsert) and deleted docs are removed; content hashes to skip unchanged docs; timestamps as metadata with recency boosting; and monitoring of index lag.

</details>

<a id="q-24"></a>
**24. How do you make a RAG pipeline fast?**

<details class="qa-answer">
<summary>Show answer</summary>

Faster embedding models (or cached query embeddings), well-tuned ANN parameters, smaller candidate sets for reranking or a lighter reranker, parallel retrieval across sources, prompt caching for static parts, fewer and shorter chunks, a smaller or faster generation model, streaming, and semantic caching for frequent questions.

</details>

<a id="q-25"></a>
**25. What does metadata filtering add to retrieval?**

<details class="qa-answer">
<summary>Show answer</summary>

Restricting search with structured attributes (source, date, product, language, department, user permissions) before or during vector search. It improves precision, enforces access control and enables time-scoped queries. Filters can be extracted from the query by an LLM.

</details>

<a id="q-26"></a>
**26. RAG or fine-tuning: how do you choose?**

<details class="qa-answer">
<summary>Show answer</summary>

RAG for knowledge: changing, private or large corpora, with citations and access control. Fine-tuning for behavior: format, tone, domain style, specialized tasks, or lower latency and cost via a smaller model. They combine well: fine-tune a model to use retrieved context better. (see [6.1](../guide-06-peft.md#sec-6-1))

</details>

<a id="q-27"></a>
**27. Context windows keep growing. When do you still need RAG?**

<details class="qa-answer">
<summary>Show answer</summary>

Long context fits small, stable corpora, whole-document reasoning, and prototypes. RAG wins when the corpus exceeds the window, when cost and latency per query matter, when data changes often, when you need per-user permissions, and when you want citations. Often combined: retrieve a few large relevant documents and give them in full.

</details>

<a id="q-28"></a>
**28. Explain query rewriting techniques such as HyDE, decomposition and step-back prompting.**

<details class="qa-answer">
<summary>Show answer</summary>

Rewriting the query before retrieval. *HyDE*: generate a hypothetical answer and embed that, matching answer-like documents. *Decomposition*: split complex questions into sub-queries. *Step-back*: generate a more general question to retrieve background principles. Also conversational rewriting to standalone queries and multi-query expansion.

</details>

<a id="q-29"></a>
**29. How do you add reliable citations to RAG answers?**

<details class="qa-answer">
<summary>Show answer</summary>

Give each chunk an ID with source metadata in the prompt, instruct the model to cite IDs after each claim, then map IDs to links or page numbers in the UI. Verify citations post hoc (does the cited chunk support the claim?) and drop or flag unsupported ones. Some APIs offer built-in citation features.

</details>

<a id="q-30"></a>
**30. How do you scale RAG to millions of documents?**

<details class="qa-answer">
<summary>Show answer</summary>

Distributed ingestion with queues and batch embedding; sharded vector indexes (HNSW per shard, or IVF-PQ / DiskANN for memory efficiency); vector compression (PQ, int8, binary, Matryoshka truncation); metadata partitioning (per tenant, per source); hybrid search; caching; and horizontal scaling of query services. Monitor recall as you compress.

</details>

<a id="q-31"></a>
**31. How does parent-child (small-to-big) chunking work?**

<details class="qa-answer">
<summary>Show answer</summary>

Index small child chunks (precise embeddings) but return their larger parent section to the LLM (enough context). It separates the retrieval unit from the generation unit, fixing the small-vs-large chunk trade-off.

</details>

<a id="q-32"></a>
**32. Scenario: the right passage is in the prompt, but the answer is still wrong. What now?**

<details class="qa-answer">
<summary>Show answer</summary>

Confirm the right chunk is actually in the final prompt. Then: stronger grounding instructions with permission to say "not found"; fewer, reranked chunks to reduce noise; put the key chunk at the edges; require citations; lower temperature; add a faithfulness check that regenerates or flags unsupported claims; try a stronger model.

</details>

<a id="q-33"></a>
**33. Scenario: overlapping chunks fill results with near-duplicates. How do you fix it?**

<details class="qa-answer">
<summary>Show answer</summary>

Reduce overlap; merge adjacent retrieved chunks from the same document; deduplicate by chunk ID ranges or near-duplicate detection (embedding similarity or MinHash); use Maximal Marginal Relevance (MMR) to balance relevance and diversity; or switch to parent-child retrieval.

</details>

<a id="q-34"></a>
**34. Scenario: retrieval slows down as the corpus grows. How do you speed it up?**

<details class="qa-answer">
<summary>Show answer</summary>

Profile which stage is slow. Tune ANN parameters (lower efSearch/nprobe within recall targets); use quantized vectors; add metadata pre-filtering to shrink the search space; shard and replicate; cache query embeddings and frequent results; use a lighter reranker on fewer candidates; and run retrieval stages in parallel.

</details>

<a id="q-35"></a>
**35. Scenario: search returns the same content several times. How do you dedupe?**

<details class="qa-answer">
<summary>Show answer</summary>

Deduplicate at ingestion (exact hashes, MinHash/LSH for near-duplicates, canonical document versions) and at query time (collapse results with the same doc ID or high embedding similarity; MMR). Fix upstream causes like the same document synced from several sources.

</details>

<a id="q-36"></a>
**36. Scenario: employees must only see documents they're allowed to see. How do you enforce that?**

<details class="qa-answer">
<summary>Show answer</summary>

Store ACL metadata (allowed users/groups) on every chunk, synced from the source system; resolve the user's groups at query time; filter inside the vector search (pre-filtering), never after the LLM has seen the text; partition indexes per tenant for strong isolation; re-sync permission changes quickly; avoid caching answers across users; and audit log access.

</details>

<a id="q-37"></a>
**37. Scenario: retrieval misses queries full of domain jargon. What do you change?**

<details class="qa-answer">
<summary>Show answer</summary>

Add hybrid search with BM25 for exact terms; expand queries with a domain glossary or acronym map; fine-tune the embedding model on domain query–document pairs; use contextual chunk headers; and use a reranker fine-tuned on the domain.

</details>

<a id="q-38"></a>
**38. Scenario: your text-only RAG must now handle images and tables. How do you extend it?**

<details class="qa-answer">
<summary>Show answer</summary>

Parse tables into Markdown/HTML with summaries; caption images and charts with a vision-language model and index the captions; or use multimodal embeddings (CLIP-style) or page-image retrieval (ColPali); store references to the original image so the answering model (a VLM) can see it at generation time.

</details>

<a id="q-39"></a>
**39. Scenario: documents change often and old versions still matter. How do you version the knowledge base?**

<details class="qa-answer">
<summary>Show answer</summary>

Version documents with IDs, version numbers and effective dates in metadata; keep old versions queryable for "as of" questions or mark them superseded; filter to the latest by default; use blue-green index builds for embedding-model changes; and log which version each answer cited for auditability.

</details>

<a id="q-40"></a>
**40. Scenario: questions that need two or more hops fail. How do you fix them?**

<details class="qa-answer">
<summary>Show answer</summary>

Query decomposition, iterative/agentic retrieval where each hop's findings refine the next query, entity linking or a knowledge graph, larger candidate sets with reranking, and evaluation on a dedicated multi-hop test set.

</details>

<a id="q-41"></a>
**41. Scenario: two sources give conflicting answers. How should the system resolve it?**

<details class="qa-answer">
<summary>Show answer</summary>

Add authority and recency metadata (official policy > wiki > chat logs; newest effective date wins); rank by them; instruct the model to surface conflicts with sources and dates rather than silently pick one; dedupe and retire stale content; and report conflicts to content owners.

</details>

<a id="q-42"></a>
**42. Scenario: users keep getting stale answers. How do you keep RAG current?**

<details class="qa-answer">
<summary>Show answer</summary>

Incremental sync with low lag, deletion handling, recency metadata and boosting, expiry dates on time-sensitive content, cache invalidation tied to document updates, and monitoring that compares answers with the latest sources.

</details>

<a id="q-43"></a>
**43. Scenario: PDFs with tables and multi-column layouts parse badly. What do you do?**

<details class="qa-answer">
<summary>Show answer</summary>

Use layout-aware parsers (e.g. Docling, Unstructured, PyMuPDF with layout analysis, Azure Document Intelligence, LlamaParse) or VLM-based parsing that reads page images; handle multi-column order, headers and footers; extract tables as structured Markdown; OCR scanned pages; and evaluate parsing quality on a sample of hard documents before tuning anything downstream.

</details>

---

[← 20.4](practice-04-inference-serving.md) · [Practice Hub](index.md) · [Guide Hub](../index.md) · [20.6 →](practice-06-embeddings-vector-search.md)
