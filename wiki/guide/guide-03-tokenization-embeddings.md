---
title: "Part 3 — Tokenization & Embeddings"
aliases: []
tags: [guide, tokenization, embeddings]
related: ["[[embedding-evaluation]]", "[[embedding-models]]", "[[reranking]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 3 — Tokenization & Embeddings

> **⏱ ~2 min read** · **Practice:** [Core LLM Concepts (83 Qs)](practice/practice-01-core-llm.md) · [Embeddings and Vector Search (26 Qs)](practice/practice-06-embeddings-vector-search.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-3-1"></a>
## 3.1 Tokenizers

| Algorithm | Idea | Used by |
|---|---|---|
| **BPE** | Start from characters/bytes, repeatedly merge the most frequent adjacent pair | GPT family (byte-level BPE), LLaMA-3 (tiktoken-style) |
| WordPiece | Merge pair maximizing likelihood gain $\frac{f(ab)}{f(a)f(b)}$ | BERT |
| Unigram LM | Start large, prune tokens that least reduce corpus likelihood; probabilistic segmentation | T5, via SentencePiece |
| SentencePiece | Library that treats input as raw stream (spaces as `▁`), supports BPE or Unigram | LLaMA-1/2, T5 |

**Byte-level BPE** guarantees no out-of-vocabulary tokens (falls back to bytes).

### Why tokenization matters in interviews

- **Vocabulary size trade-off**: bigger vocab → shorter sequences (cheaper attention, more context) but larger embedding/softmax matrices and rarer tokens are undertrained. Typical: 32k–256k.
- **Failure modes**: arithmetic (numbers split inconsistently), spelling/character counting ("how many r's in strawberry"), non-English languages costing 2–5× more tokens, leading-whitespace variants, "glitch tokens" that were in the vocab but almost never in training data.
- **Cost**: API pricing and context limits are per token. Rule of thumb for English: ~4 characters or ~0.75 words per token.

<a id="sec-3-2"></a>
## 3.2 Embeddings

- **Token embeddings**: lookup table $V \times d$, learned jointly with the model.
- **Sentence/document embeddings** for retrieval: usually a bi-encoder trained contrastively (InfoNCE with in-batch negatives plus hard negatives). Pooling: mean pooling, CLS token, or last token (for decoder-based embedders).
- **Bi-encoder vs cross-encoder**: bi-encoder embeds query and doc separately (fast, indexable); cross-encoder reads them together (accurate, slow) → use as a **reranker**.
- **Matryoshka embeddings**: trained so prefixes of the vector (e.g. first 256 of 1024 dims) are still useful → trade accuracy for storage.
- **Similarity**: cosine (normalize, then dot product), dot product (if the model was trained for it), L2.
- **Benchmarks**: MTEB (retrieval, clustering, classification, STS). Always re-evaluate on *your* domain.

<!-- crosslink:start -->
**Deep dives:** [[embedding-evaluation]] · [[embedding-models]] · [[reranking]]
<!-- crosslink:end -->

---

[← Part 2](guide-02-transformers.md) · [Guide Hub](index.md) · [Part 4 →](guide-04-pretraining.md)
