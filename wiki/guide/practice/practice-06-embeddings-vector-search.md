---
title: "Practice 20.6 — Embeddings and Vector Search"
aliases: []
tags: [guide, practice, embeddings, retrieval]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Practice 20.6 — Embeddings and Vector Search

> **🎯 26 practice questions** · Answer out loud before clicking **Show answer** · **Review theory:** [Part 3: Tokenization & Embeddings](../guide-03-tokenization-embeddings.md) · [Part 9: Retrieval-Augmented Generation (RAG)](../guide-09-rag.md)

<a id="q-1"></a>
**1. Why are embeddings so central to AI engineering?**

<details class="qa-answer">
<summary>Show answer</summary>

Fixed-length vectors that encode meaning, produced by embedding models, so similar items are close in vector space. They power semantic search, RAG, recommendations, clustering, deduplication, classification and caching.

</details>

<a id="q-2"></a>
**2. What happens inside an embedding model when it encodes a sentence?**

<details class="qa-answer">
<summary>Show answer</summary>

Tokenize the text, run it through a transformer encoder to get contextual token vectors, pool them into one vector (mean, CLS or last-token pooling), optionally project and L2-normalize. The model is trained so that relevant query–document pairs score higher than irrelevant ones.

</details>

<a id="q-3"></a>
**3. How does contrastive training produce good embeddings?**

<details class="qa-answer">
<summary>Show answer</summary>

Training that pulls positive pairs together and pushes negatives apart. For text embeddings: (query, relevant passage) pairs with the InfoNCE loss, using other passages in the batch as negatives plus mined hard negatives. Large batches and hard negatives are key to quality. CLIP applies the same idea to image–text pairs.

</details>

<a id="q-4"></a>
**4. Sparse vs dense vectors: when does each shine?**

<details class="qa-answer">
<summary>Show answer</summary>

Sparse: vocabulary-sized vectors with mostly zeros, where each dimension is a term (BM25, TF-IDF, or learned sparse like SPLADE); interpretable and great at exact matches. Dense: a few hundred to a few thousand non-zero dimensions with no direct interpretation; capture semantics and paraphrase. Hybrid search uses both.

</details>

<a id="q-5"></a>
**5. Compare cosine similarity, dot product and Euclidean distance for search.**

<details class="qa-answer">
<summary>Show answer</summary>

Cosine = a·b / (‖a‖‖b‖), angle only. Dot product = a·b, includes magnitude. Euclidean = ‖a − b‖. For L2-normalized vectors all three give the same ranking (‖a−b‖² = 2 − 2·cos). Use the metric the embedding model was trained with.

</details>

<a id="q-6"></a>
**6. What does a vector database do that a regular database doesn't?**

<details class="qa-answer">
<summary>Show answer</summary>

A system optimized to store vectors and run fast approximate nearest-neighbor search by similarity, usually with metadata filtering, hybrid search, sharding and replication. Traditional databases index exact values for equality and range queries; vector DBs answer "what's most similar?" Many traditional databases now add vector indexes (pgvector, Elasticsearch, MongoDB).

</details>

<a id="q-7"></a>
**7. How does approximate nearest-neighbor search trade accuracy for speed?**

<details class="qa-answer">
<summary>Show answer</summary>

Exact search compares the query with every vector (O(N)). ANN builds an index that searches only a promising subset: graphs (HNSW: greedy walk through neighbors), clustering (IVF: search the nearest clusters), quantization (PQ: compress vectors for fast approximate distances), or hashing (LSH). It trades a little recall for orders-of-magnitude speedups.

</details>

<a id="q-8"></a>
**8. HNSW, IVF or a flat index: how do you choose, and what does extra recall cost?**

<details class="qa-answer">
<summary>Show answer</summary>

*Flat*: exact, perfect recall, linear cost; fine up to ~100k–1M vectors or for offline evaluation. *HNSW*: multi-layer graph; high recall at low latency; memory-hungry (vectors plus links); slow builds and costly deletes. *IVF* (often with PQ): k-means partitions; lower memory, good for very large sets; recall depends on nprobe. Recall is bought with latency: raising HNSW efSearch or IVF nprobe raises recall with diminishing returns (e.g. 95%→99% can cost 2–4× latency). Benchmark on your data and pick the cheapest setting that meets the recall target.

</details>

<a id="q-9"></a>
**9. How does an embedding cache work, and when does it pay off?**

<details class="qa-answer">
<summary>Show answer</summary>

Store computed embeddings keyed by a hash of (model name/version, normalized text) in Redis or a database. Before calling the embedding model, look up the key; on a hit, reuse the vector. It saves cost and latency for repeated queries and unchanged documents during re-ingestion. Invalidate when the model changes.

</details>

<a id="q-10"></a>
**10. How do you pick an embedding model for a given use case?**

<details class="qa-answer">
<summary>Show answer</summary>

Shortlist from MTEB for your task type (retrieval vs classification vs clustering); evaluate on your own query–document pairs (recall@k, nDCG); check languages, domain, max sequence length, dimensionality and storage cost, latency, price, hosting (API vs self-hosted), licensing, and support for Matryoshka truncation or quantization.

</details>

<a id="q-11"></a>
**11. How does vector dimensionality affect quality and cost?**

<details class="qa-answer">
<summary>Show answer</summary>

The vector length (e.g. 384, 768, 1024, 3072). Higher dimensions can capture more nuance but cost more storage (N × d × bytes), memory and search time. Gains often flatten; Matryoshka models let you truncate (e.g. 3072 → 512) with small quality loss. Measure the quality–cost curve on your data.

</details>

<a id="q-12"></a>
**12. What do you have to do when you upgrade to a new embedding model?**

<details class="qa-answer">
<summary>Show answer</summary>

Vectors from different models aren't comparable, so never mix them in one index. Re-embed the corpus with the new model into a new index, evaluate it on a fixed query set, run both in parallel (shadow or A/B), then switch atomically (blue-green) and keep the old index for rollback. Store the model version with every vector.

</details>

<a id="q-13"></a>
**13. What are multimodal embeddings, and how are they trained?**

<details class="qa-answer">
<summary>Show answer</summary>

Embeddings that place different modalities (text, images, audio, video) in a shared space so you can search across them, e.g. text → image. Generated by contrastive training on paired data (CLIP, SigLIP for image–text; CLAP for audio–text), with separate encoders per modality projected to a common space.

</details>

<a id="q-14"></a>
**14. How do you serve many tenants from one vector database safely?**

<details class="qa-answer">
<summary>Show answer</summary>

Options: a shared index with a tenant_id metadata filter enforced on every query (efficient, but isolation depends on correct filtering); namespaces or partitions per tenant; or separate collections or indexes per tenant (strongest isolation, more overhead). Choose by isolation needs, tenant count and size skew. Enforce tenant scoping server-side, never trusting the client.

</details>

<a id="q-15"></a>
**15. How does quantizing embeddings save storage, and what does it cost?**

<details class="qa-answer">
<summary>Show answer</summary>

Storing vectors at lower precision: float32 → float16 (2×), int8 scalar quantization (4×), binary (32×), or product quantization (often 16–64×). Search runs on compressed vectors, often followed by rescoring the top candidates with full-precision vectors to recover accuracy.

</details>

<a id="q-16"></a>
**16. How do you evaluate an embedding model?**

<details class="qa-answer">
<summary>Show answer</summary>

Public: MTEB (retrieval, STS, classification, clustering, reranking). Private, which matters more: a labeled set of real queries with relevant documents; measure recall@k, MRR and nDCG; check failure categories (short queries, jargon, multilingual); and compare end-to-end RAG answer quality, latency and cost.

</details>

<a id="q-17"></a>
**17. What role does metadata play in a vector store?**

<details class="qa-answer">
<summary>Show answer</summary>

Attributes stored with each vector (source, date, author, tenant, permissions, type, language). They enable filtered search, access control, recency boosting, faceting, deduplication, citation display and deletion by source.

</details>

<a id="q-18"></a>
**18. How do you search over billions of vectors?**

<details class="qa-answer">
<summary>Show answer</summary>

Compression (PQ, int8, binary) to fit in memory; disk-based indexes (DiskANN, SPANN) or IVF-PQ; sharding across machines with scatter-gather queries; replication for throughput; GPU-accelerated search (FAISS GPU, CAGRA); partitioning by metadata to search subsets; and a two-stage approach with coarse compressed search then exact rescoring.

</details>

<a id="q-19"></a>
**19. How does hybrid keyword-plus-vector search work?**

<details class="qa-answer">
<summary>Show answer</summary>

Running BM25 (or SPLADE) and dense vector search together and fusing scores, via Reciprocal Rank Fusion or weighted normalized scores. It captures both exact-term matches and semantic similarity, and typically beats either alone on real-world queries. (see [9.4](../guide-09-rag.md#sec-9-4))

</details>

<a id="q-20"></a>
**20. How do you fine-tune an embedding model for your domain?**

<details class="qa-answer">
<summary>Show answer</summary>

Collect (query, relevant passage) pairs from logs, click data, or LLM-generated questions per chunk; mine hard negatives (BM25 or current-model near-misses that aren't relevant); train with contrastive loss (e.g. Multiple Negatives Ranking Loss in sentence-transformers); evaluate recall@k against the base model on held-out queries; then re-embed the corpus.

</details>

<a id="q-21"></a>
**21. Scenario: the vector index uses too much RAM. How do you shrink it?**

<details class="qa-answer">
<summary>Show answer</summary>

Quantize vectors (int8, binary or PQ with rescoring); truncate dimensions with a Matryoshka model; switch from HNSW to IVF-PQ or a disk-based index; deduplicate chunks; remove stale data; store raw text and metadata elsewhere; and tune HNSW's M parameter.

</details>

<a id="q-22"></a>
**22. Scenario: the vector store falls over at a few million vectors. How do you scale it?**

<details class="qa-answer">
<summary>Show answer</summary>

Identify whether it's memory, CPU or ingestion. Then use an ANN index (not flat), shard horizontally, add replicas for query throughput, batch inserts and build indexes offline, compress vectors, use metadata partitioning, or move to a managed or distributed engine (Milvus, Qdrant cluster, Vespa, OpenSearch).

</details>

<a id="q-23"></a>
**23. Scenario: a new embedding model outputs a different dimension from production. How do you migrate?**

<details class="qa-answer">
<summary>Show answer</summary>

You can't mix them, so build a new index with the new model's vectors, back-fill by re-embedding all documents (batch job), dual-write new documents to both indexes during migration, evaluate, then cut over and retire the old index. Projection/adapter mappings between spaces exist but lose quality; use them only as a temporary bridge.

</details>

<a id="q-24"></a>
**24. Scenario: results have high similarity scores but are irrelevant. What's going on, and how do you fix it?**

<details class="qa-answer">
<summary>Show answer</summary>

Similarity scores are relative, not calibrated. Check for chunk problems (boilerplate-heavy chunks match everything), query/document asymmetry (use the model's query/passage prefixes or instructions), and model–domain mismatch. Then: add a reranker, hybrid search, metadata filters, better chunking, a domain-tuned embedding model, and thresholds calibrated on labeled data.

</details>

<a id="q-25"></a>
**25. Scenario: search quality collapsed right after an embedding model rollout. What do you do?**

<details class="qa-answer">
<summary>Show answer</summary>

Roll back to the previous model and index immediately. Then check for mixed vector spaces (queries embedded with the new model against documents embedded with the old), wrong normalization or prefixes, or a truncated re-index. Redeploy only after offline evaluation and shadow testing, with a blue-green index cutover.

</details>

<a id="q-26"></a>
**26. Scenario: one- and two-word queries return poor results. How do you improve them?**

<details class="qa-answer">
<summary>Show answer</summary>

Short queries lack context. Use hybrid search (BM25 helps on keywords); expand queries with an LLM or synonyms; HyDE; use personalization or session context; add autocomplete and query suggestions; fine-tune the embedding model on short real queries; and rerank.

</details>

---

[← 20.5](practice-05-rag-retrieval.md) · [Practice Hub](index.md) · [Guide Hub](../index.md) · [20.7 →](practice-07-agents-tool-use.md)
