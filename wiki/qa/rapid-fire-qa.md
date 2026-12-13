---
title: "Rapid-Fire AI Engineering Q&A (80 Questions)"
tags: [qa, rapid-fire, transformers, rag, agents, inference, alignment, evaluation, llmops]
related: ["[[attention-mechanism]]", "[[kv-cache]]", "[[rag-systems]]", "[[lora-qlora]]", "[[rlhf]]", "[[llm-evaluation]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
last_updated: 2026-12-13
---

# Rapid-Fire AI Engineering Q&A (80 Questions)

> Imported from `raw/guide/ai-engineering-interview-revision-guide.md` (Part 18). For active-recall flashcards, see [[guide-18-rapid-fire-qa]].

---

## L1 — Foundations & Recall

### Q1. Why scale attention by $\sqrt{d_k}$?

**A:** Dot-product variance grows with $d_k$; large logits saturate softmax and kill gradients.

---

### Q2. Why multi-head instead of one big head?

**A:** Lets the model attend to different subspaces/relations simultaneously at the same cost.

---

### Q3. What is the computational complexity of self-attention?

**A:** $O(n^2 d)$ time, $O(n^2)$ memory for scores (FlashAttention brings memory to $O(n)$).

---

### Q4. Encoder vs decoder attention?

**A:** Encoder is bidirectional; decoder uses a causal mask; cross-attention takes Q from the decoder and K/V from the encoder.

---

### Q5. Why pre-norm?

**A:** Clean residual stream, stable gradients at depth, less dependence on warmup.

---

### Q6. RMSNorm vs LayerNorm?

**A:** RMSNorm skips mean subtraction and bias; cheaper, similar quality.

---

### Q7. What does RoPE do?

**A:** Rotates Q and K by position-dependent angles so their dot product depends on relative position.

---

### Q8. Why can't learned absolute positions extrapolate?

**A:** No embedding exists for unseen positions.

---

### Q9. What is the KV cache and why does it help?

**A:** Stores past keys/values so each decode step computes only the new token: $O(n)$ per step instead of $O(n^2)$.

---

### Q10. MQA vs GQA?

**A:** MQA shares one K/V head across all query heads; GQA shares among groups. Both shrink the KV cache; GQA keeps more quality.

---

### Q11. What is weight tying?

**A:** Sharing input embedding and output projection matrices; saves params, common in small models.

---

### Q12. Why do LLMs use SwiGLU?

**A:** Gating improves quality at equal compute in empirical studies.

---

### Q13. What is an MoE's main engineering challenge?

**A:** Load balancing and all-to-all communication; memory for all experts.

---

### Q14. What makes FlashAttention fast if FLOPs are unchanged?

**A:** It minimizes reads/writes to HBM via tiling and online softmax; attention is memory-bound.

---

### Q15. What are attention sinks?

**A:** Initial tokens absorb large attention mass; keeping them lets sliding-window caches stay stable (StreamingLLM).

---

### Q16. Explain $C \approx 6ND$.

**A:** 2 FLOPs per param per token forward (multiply-add), ~4 backward.

---

### Q17. What did Chinchilla change?

**A:** Showed earlier models were under-trained; scale data with params (~20 tokens/param).

---

### Q18. Why train smaller models on more tokens than Chinchilla suggests?

**A:** Inference cost dominates lifetime cost.

---

### Q19. Why warmup?

**A:** Adam's moment estimates are noisy early; large initial updates destabilize training.

---

### Q20. What causes loss spikes and how do you handle them?

**A:** Bad data, high LR, logit growth. Clip grads, QK-norm/z-loss, skip batches, roll back.

---

### Q21. What is ZeRO-3 / FSDP?

**A:** Shard params, grads and optimizer states across data-parallel ranks; gather each layer's params just in time.

---

### Q22. When do you use tensor parallelism?

**A:** When a layer is too large or for lower latency; needs high-bandwidth interconnect.

---

### Q23. What is activation checkpointing?

**A:** Store only some activations and recompute others in backward: trades ~30% compute for large memory savings.

---

### Q24. How do you deduplicate a web-scale corpus?

**A:** Exact hashing plus MinHash/LSH near-duplicate detection.

---

### Q25. What is data contamination and how do you detect it?

**A:** Eval data in training data; n-gram overlap, canaries, rephrased/time-split benchmarks.

---

### Q26. What does SFT teach?

**A:** Format, instruction-following, style; little new knowledge.

---

### Q27. Why mask prompt tokens in SFT loss?

**A:** We want to learn responses, not to model user prompts.

---

### Q28. How is a reward model trained?

**A:** Pairwise Bradley–Terry loss on chosen vs rejected responses.

---

### Q29. Why is there a KL term in RLHF?

**A:** Prevent reward hacking and drift from the reference model.

---

### Q30. How does DPO avoid a reward model?

**A:** It reparameterizes the reward as the log-ratio of policy to reference, giving a closed-form classification loss.

---

### Q31. DPO failure modes?

**A:** Overfitting to preference data, lowering likelihood of chosen responses, no exploration, length exploitation.

---

### Q32. What is GRPO?

**A:** PPO-style RL with a group-mean baseline instead of a learned critic.

---

### Q33. What is RLVR?

**A:** RL where the reward comes from a programmatic verifier (tests, exact answers).

---

### Q34. ORM vs PRM?

**A:** Outcome reward scores the final answer; process reward scores each step.

---

### Q35. What is Constitutional AI?

**A:** Self-critique and revision against written principles plus RL from AI feedback.

---

### Q36. What is reward hacking? Give an example.

**A:** Exploiting RM flaws, e.g. longer answers scoring higher regardless of quality.

---

### Q37. What is sycophancy and how might you reduce it?

**A:** Telling users what they want to hear; targeted preference data, evals with planted false user beliefs, RM debiasing.

---

### Q38. How does LoRA work?

**A:** Learn a low-rank update $BA$ to frozen weights; $B$ zero-initialized.

---

### Q39. Why does LoRA add no inference latency?

**A:** $BA$ can be merged into $W_0$.

---

### Q40. What's new in QLoRA?

**A:** 4-bit NF4 base weights, double quantization, paged optimizers.

---

### Q41. Fine-tuning vs RAG?

**A:** RAG for knowledge/freshness/citations; fine-tuning for behavior, format, latency/cost on narrow tasks.

---

### Q42. How do you prevent catastrophic forgetting?

**A:** LoRA, replay of general data, lower LR, fewer epochs, regression evals.

---

### Q43. What's a chat template and why does it matter?

**A:** The exact role/special-token format the model was trained with; mismatches degrade quality badly.

---

### Q44. Prefill vs decode bottlenecks?

**A:** Prefill compute-bound; decode memory-bandwidth-bound.

---

### Q45. TTFT vs TPOT?

**A:** Time to first token (prefill + queue) vs time per subsequent token.

---

### Q46. What is continuous batching?

**A:** Iteration-level scheduling so requests enter/leave the batch every step.

---

### Q47. What problem does PagedAttention solve?

**A:** KV cache fragmentation; enables sharing and higher batch sizes.

---

### Q48. How does speculative decoding preserve the output distribution?

**A:** Rejection sampling: accept with $\min(1,p/q)$, resample from the normalized residual $\max(0, p-q)$.

---

### Q49. GPTQ vs AWQ?

**A:** GPTQ uses second-order error compensation layer by layer; AWQ scales salient channels identified by activation magnitude.

---

### Q50. Why is activation quantization harder than weight quantization?

**A:** Activation outliers in a few channels.

---

### Q51. Top-k vs top-p?

**A:** Fixed number of tokens vs adaptive set by cumulative probability.

---

### Q52. How do you guarantee valid JSON?

**A:** Constrained decoding with a grammar/schema; otherwise validate-and-repair.

---

### Q53. How much GPU memory to serve a 13B model in FP16 with 8 concurrent 4k-token requests?

**A:** Weights 26 GB + KV (≈0.8 MB/token for 13B MHA: 40 layers × 5120 × 2 × 2 B) × 32k tokens ≈ 26 GB → ~55–60 GB with overhead.

---

### Q54. What is prefix caching?

**A:** Reuse the KV cache for repeated prompt prefixes across requests.

---

### Q55. Why hybrid search?

**A:** Dense handles semantics; sparse handles exact terms. Fuse with RRF.

---

### Q56. Bi-encoder vs cross-encoder?

**A:** Independent embeddings (fast, indexable) vs joint encoding (accurate, used for reranking).

---

### Q57. How does HNSW work?

**A:** Hierarchical navigable small-world graph; greedy search from sparse top layer to dense bottom layer.

---

### Q58. What is HyDE?

**A:** Embed a generated hypothetical answer instead of the raw query.

---

### Q59. How do you choose chunk size?

**A:** Empirically on your eval set; balance precision vs context; consider document structure.

---

### Q60. How do you enforce permissions in RAG?

**A:** Store ACL metadata and filter at retrieval time.

---

### Q61. How do you evaluate a RAG system?

**A:** Retrieval (recall@k, MRR, nDCG) and generation (faithfulness, relevance, correctness) separately, then end-to-end and online.

---

### Q62. What is "lost in the middle"?

**A:** Models use information at the start/end of long contexts better than in the middle.

---

### Q63. When would you choose long context over RAG?

**A:** Small, static corpus; whole-document reasoning; latency/cost acceptable.

---

### Q64. What is GraphRAG good for?

**A:** Global/thematic questions and multi-hop relations across a corpus.

---

### Q65. Workflow vs agent?

**A:** Predefined code paths vs model-directed control flow.

---

### Q66. What is ReAct?

**A:** Interleaving reasoning traces with tool actions and observations.

---

### Q67. How do you stop an agent looping forever?

**A:** Step and cost budgets, loop detection, termination criteria.

---

### Q68. What is MCP?

**A:** An open protocol connecting LLM apps (hosts/clients) to servers that expose tools, resources and prompts.

---

### Q69. How do you defend against indirect prompt injection in agents?

**A:** Treat tool/web content as untrusted data, least privilege, confirmations for side effects, isolation of untrusted content.

---

### Q70. When are multi-agent systems worth it?

**A:** Parallelizable breadth tasks, context isolation; not for tightly coupled tasks where coordination overhead dominates.

---

### Q71. How do you evaluate an agent?

**A:** Task success over many trials in sandboxed environments, plus trajectory metrics (steps, cost, policy violations).

---

### Q72. Biases of LLM-as-judge?

**A:** Position, verbosity, self-preference. Mitigate with swaps, rubrics, validation against humans.

---

### Q73. Why are BLEU/ROUGE poor for chat?

**A:** Many valid answers; n-gram overlap doesn't capture correctness or helpfulness.

---

### Q74. How big should an eval set be?

**A:** Big enough that CIs separate the systems you compare; with n=100 the CI is ~±8–10 points, so use more for small deltas.

---

### Q75. How do you detect hallucinations?

**A:** Claim-level verification against sources, self-consistency, uncertainty signals.

---

### Q76. Can prompt injection be fully prevented?

**A:** No; limit blast radius through architecture.

---

### Q77. What goes in a guardrail layer?

**A:** Input classifiers, PII redaction, output validation (schema, toxicity, grounding, policy).

---

### Q78. How do you reduce LLM cost by 5×?

**A:** Model routing, prompt caching, shorter context, batching, distillation to a small model.

---

### Q79. What would you monitor in production?

**A:** Latency percentiles, errors, tokens/cost, quality scores, feedback, drift, safety flags.

---

### Q80. How do you roll out a new model version safely?

**A:** Offline evals → shadow → canary → A/B with guardrail metrics → rollout, with rollback ready.

---
