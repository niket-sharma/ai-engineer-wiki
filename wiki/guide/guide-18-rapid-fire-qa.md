---
title: "Part 18 — Rapid-Fire Q&A Bank"
aliases: []
tags: [guide, qa, rapid-fire]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 18 — Rapid-Fire Q&A Bank

> **⏱ ~7 min read** · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

*Cover the answer, say yours out loud, then check.*

<a id="rf-fundamentals-transformers"></a>
## Fundamentals & transformers

<a id="rf-q-1"></a>
**1. Why scale attention by $\sqrt{d_k}$?**

<details class="qa-answer">
<summary>Show answer</summary>

Dot-product variance grows with $d_k$; large logits saturate softmax and kill gradients.

</details>

<a id="rf-q-2"></a>
**2. Why multi-head instead of one big head?**

<details class="qa-answer">
<summary>Show answer</summary>

Lets the model attend to different subspaces/relations simultaneously at the same cost.

</details>

<a id="rf-q-3"></a>
**3. What is the computational complexity of self-attention?**

<details class="qa-answer">
<summary>Show answer</summary>

$O(n^2 d)$ time, $O(n^2)$ memory for scores (FlashAttention brings memory to $O(n)$).

</details>

<a id="rf-q-4"></a>
**4. Encoder vs decoder attention?**

<details class="qa-answer">
<summary>Show answer</summary>

Encoder is bidirectional; decoder uses a causal mask; cross-attention takes Q from the decoder and K/V from the encoder.

</details>

<a id="rf-q-5"></a>
**5. Why pre-norm?**

<details class="qa-answer">
<summary>Show answer</summary>

Clean residual stream, stable gradients at depth, less dependence on warmup.

</details>

<a id="rf-q-6"></a>
**6. RMSNorm vs LayerNorm?**

<details class="qa-answer">
<summary>Show answer</summary>

RMSNorm skips mean subtraction and bias; cheaper, similar quality.

</details>

<a id="rf-q-7"></a>
**7. What does RoPE do?**

<details class="qa-answer">
<summary>Show answer</summary>

Rotates Q and K by position-dependent angles so their dot product depends on relative position.

</details>

<a id="rf-q-8"></a>
**8. Why can't learned absolute positions extrapolate?**

<details class="qa-answer">
<summary>Show answer</summary>

No embedding exists for unseen positions.

</details>

<a id="rf-q-9"></a>
**9. What is the KV cache and why does it help?**

<details class="qa-answer">
<summary>Show answer</summary>

Stores past keys/values so each decode step computes only the new token: $O(n)$ per step instead of $O(n^2)$.

</details>

<a id="rf-q-10"></a>
**10. MQA vs GQA?**

<details class="qa-answer">
<summary>Show answer</summary>

MQA shares one K/V head across all query heads; GQA shares among groups. Both shrink the KV cache; GQA keeps more quality.

</details>

<a id="rf-q-11"></a>
**11. What is weight tying?**

<details class="qa-answer">
<summary>Show answer</summary>

Sharing input embedding and output projection matrices; saves params, common in small models.

</details>

<a id="rf-q-12"></a>
**12. Why do LLMs use SwiGLU?**

<details class="qa-answer">
<summary>Show answer</summary>

Gating improves quality at equal compute in empirical studies.

</details>

<a id="rf-q-13"></a>
**13. What is an MoE's main engineering challenge?**

<details class="qa-answer">
<summary>Show answer</summary>

Load balancing and all-to-all communication; memory for all experts.

</details>

<a id="rf-q-14"></a>
**14. What makes FlashAttention fast if FLOPs are unchanged?**

<details class="qa-answer">
<summary>Show answer</summary>

It minimizes reads/writes to HBM via tiling and online softmax; attention is memory-bound.

</details>

<a id="rf-q-15"></a>
**15. What are attention sinks?**

<details class="qa-answer">
<summary>Show answer</summary>

Initial tokens absorb large attention mass; keeping them lets sliding-window caches stay stable (StreamingLLM).

</details>


<a id="rf-training"></a>
## Training

<a id="rf-q-16"></a>
**16. Explain $C \approx 6ND$.**

<details class="qa-answer">
<summary>Show answer</summary>

2 FLOPs per param per token forward (multiply-add), ~4 backward.

</details>

<a id="rf-q-17"></a>
**17. What did Chinchilla change?**

<details class="qa-answer">
<summary>Show answer</summary>

Showed earlier models were under-trained; scale data with params (~20 tokens/param).

</details>

<a id="rf-q-18"></a>
**18. Why train smaller models on more tokens than Chinchilla suggests?**

<details class="qa-answer">
<summary>Show answer</summary>

Inference cost dominates lifetime cost.

</details>

<a id="rf-q-19"></a>
**19. Why warmup?**

<details class="qa-answer">
<summary>Show answer</summary>

Adam's moment estimates are noisy early; large initial updates destabilize training.

</details>

<a id="rf-q-20"></a>
**20. What causes loss spikes and how do you handle them?**

<details class="qa-answer">
<summary>Show answer</summary>

Bad data, high LR, logit growth. Clip grads, QK-norm/z-loss, skip batches, roll back.

</details>

<a id="rf-q-21"></a>
**21. What is ZeRO-3 / FSDP?**

<details class="qa-answer">
<summary>Show answer</summary>

Shard params, grads and optimizer states across data-parallel ranks; gather each layer's params just in time.

</details>

<a id="rf-q-22"></a>
**22. When do you use tensor parallelism?**

<details class="qa-answer">
<summary>Show answer</summary>

When a layer is too large or for lower latency; needs high-bandwidth interconnect.

</details>

<a id="rf-q-23"></a>
**23. What is activation checkpointing?**

<details class="qa-answer">
<summary>Show answer</summary>

Store only some activations and recompute others in backward: trades ~30% compute for large memory savings.

</details>

<a id="rf-q-24"></a>
**24. How do you deduplicate a web-scale corpus?**

<details class="qa-answer">
<summary>Show answer</summary>

Exact hashing plus MinHash/LSH near-duplicate detection.

</details>

<a id="rf-q-25"></a>
**25. What is data contamination and how do you detect it?**

<details class="qa-answer">
<summary>Show answer</summary>

Eval data in training data; n-gram overlap, canaries, rephrased/time-split benchmarks.

</details>


<a id="rf-post-training"></a>
## Post-training

<a id="rf-q-26"></a>
**26. What does SFT teach?**

<details class="qa-answer">
<summary>Show answer</summary>

Format, instruction-following, style; little new knowledge.

</details>

<a id="rf-q-27"></a>
**27. Why mask prompt tokens in SFT loss?**

<details class="qa-answer">
<summary>Show answer</summary>

We want to learn responses, not to model user prompts.

</details>

<a id="rf-q-28"></a>
**28. How is a reward model trained?**

<details class="qa-answer">
<summary>Show answer</summary>

Pairwise Bradley–Terry loss on chosen vs rejected responses.

</details>

<a id="rf-q-29"></a>
**29. Why is there a KL term in RLHF?**

<details class="qa-answer">
<summary>Show answer</summary>

Prevent reward hacking and drift from the reference model.

</details>

<a id="rf-q-30"></a>
**30. How does DPO avoid a reward model?**

<details class="qa-answer">
<summary>Show answer</summary>

It reparameterizes the reward as the log-ratio of policy to reference, giving a closed-form classification loss.

</details>

<a id="rf-q-31"></a>
**31. DPO failure modes?**

<details class="qa-answer">
<summary>Show answer</summary>

Overfitting to preference data, lowering likelihood of chosen responses, no exploration, length exploitation.

</details>

<a id="rf-q-32"></a>
**32. What is GRPO?**

<details class="qa-answer">
<summary>Show answer</summary>

PPO-style RL with a group-mean baseline instead of a learned critic.

</details>

<a id="rf-q-33"></a>
**33. What is RLVR?**

<details class="qa-answer">
<summary>Show answer</summary>

RL where the reward comes from a programmatic verifier (tests, exact answers).

</details>

<a id="rf-q-34"></a>
**34. ORM vs PRM?**

<details class="qa-answer">
<summary>Show answer</summary>

Outcome reward scores the final answer; process reward scores each step.

</details>

<a id="rf-q-35"></a>
**35. What is Constitutional AI?**

<details class="qa-answer">
<summary>Show answer</summary>

Self-critique and revision against written principles plus RL from AI feedback.

</details>

<a id="rf-q-36"></a>
**36. What is reward hacking? Give an example.**

<details class="qa-answer">
<summary>Show answer</summary>

Exploiting RM flaws, e.g. longer answers scoring higher regardless of quality.

</details>

<a id="rf-q-37"></a>
**37. What is sycophancy and how might you reduce it?**

<details class="qa-answer">
<summary>Show answer</summary>

Telling users what they want to hear; targeted preference data, evals with planted false user beliefs, RM debiasing.

</details>


<a id="rf-peft-fine-tuning"></a>
## PEFT & fine-tuning

<a id="rf-q-38"></a>
**38. How does LoRA work?**

<details class="qa-answer">
<summary>Show answer</summary>

Learn a low-rank update $BA$ to frozen weights; $B$ zero-initialized.

</details>

<a id="rf-q-39"></a>
**39. Why does LoRA add no inference latency?**

<details class="qa-answer">
<summary>Show answer</summary>

$BA$ can be merged into $W_0$.

</details>

<a id="rf-q-40"></a>
**40. What's new in QLoRA?**

<details class="qa-answer">
<summary>Show answer</summary>

4-bit NF4 base weights, double quantization, paged optimizers.

</details>

<a id="rf-q-41"></a>
**41. Fine-tuning vs RAG?**

<details class="qa-answer">
<summary>Show answer</summary>

RAG for knowledge/freshness/citations; fine-tuning for behavior, format, latency/cost on narrow tasks.

</details>

<a id="rf-q-42"></a>
**42. How do you prevent catastrophic forgetting?**

<details class="qa-answer">
<summary>Show answer</summary>

LoRA, replay of general data, lower LR, fewer epochs, regression evals.

</details>

<a id="rf-q-43"></a>
**43. What's a chat template and why does it matter?**

<details class="qa-answer">
<summary>Show answer</summary>

The exact role/special-token format the model was trained with; mismatches degrade quality badly.

</details>


<a id="rf-inference"></a>
## Inference

<a id="rf-q-44"></a>
**44. Prefill vs decode bottlenecks?**

<details class="qa-answer">
<summary>Show answer</summary>

Prefill compute-bound; decode memory-bandwidth-bound.

</details>

<a id="rf-q-45"></a>
**45. TTFT vs TPOT?**

<details class="qa-answer">
<summary>Show answer</summary>

Time to first token (prefill + queue) vs time per subsequent token.

</details>

<a id="rf-q-46"></a>
**46. What is continuous batching?**

<details class="qa-answer">
<summary>Show answer</summary>

Iteration-level scheduling so requests enter/leave the batch every step.

</details>

<a id="rf-q-47"></a>
**47. What problem does PagedAttention solve?**

<details class="qa-answer">
<summary>Show answer</summary>

KV cache fragmentation; enables sharing and higher batch sizes.

</details>

<a id="rf-q-48"></a>
**48. How does speculative decoding preserve the output distribution?**

<details class="qa-answer">
<summary>Show answer</summary>

Rejection sampling: accept with $\min(1,p/q)$, resample from the normalized residual $\max(0, p-q)$.

</details>

<a id="rf-q-49"></a>
**49. GPTQ vs AWQ?**

<details class="qa-answer">
<summary>Show answer</summary>

GPTQ uses second-order error compensation layer by layer; AWQ scales salient channels identified by activation magnitude.

</details>

<a id="rf-q-50"></a>
**50. Why is activation quantization harder than weight quantization?**

<details class="qa-answer">
<summary>Show answer</summary>

Activation outliers in a few channels.

</details>

<a id="rf-q-51"></a>
**51. Top-k vs top-p?**

<details class="qa-answer">
<summary>Show answer</summary>

Fixed number of tokens vs adaptive set by cumulative probability.

</details>

<a id="rf-q-52"></a>
**52. How do you guarantee valid JSON?**

<details class="qa-answer">
<summary>Show answer</summary>

Constrained decoding with a grammar/schema; otherwise validate-and-repair.

</details>

<a id="rf-q-53"></a>
**53. How much GPU memory to serve a 13B model in FP16 with 8 concurrent 4k-token requests?**

<details class="qa-answer">
<summary>Show answer</summary>

Weights 26 GB + KV (≈0.8 MB/token for 13B MHA: 40 layers × 5120 × 2 × 2 B) × 32k tokens ≈ 26 GB → ~55–60 GB with overhead.

</details>

<a id="rf-q-54"></a>
**54. What is prefix caching?**

<details class="qa-answer">
<summary>Show answer</summary>

Reuse the KV cache for repeated prompt prefixes across requests.

</details>


<a id="rf-rag"></a>
## RAG

<a id="rf-q-55"></a>
**55. Why hybrid search?**

<details class="qa-answer">
<summary>Show answer</summary>

Dense handles semantics; sparse handles exact terms. Fuse with RRF.

</details>

<a id="rf-q-56"></a>
**56. Bi-encoder vs cross-encoder?**

<details class="qa-answer">
<summary>Show answer</summary>

Independent embeddings (fast, indexable) vs joint encoding (accurate, used for reranking).

</details>

<a id="rf-q-57"></a>
**57. How does HNSW work?**

<details class="qa-answer">
<summary>Show answer</summary>

Hierarchical navigable small-world graph; greedy search from sparse top layer to dense bottom layer.

</details>

<a id="rf-q-58"></a>
**58. What is HyDE?**

<details class="qa-answer">
<summary>Show answer</summary>

Embed a generated hypothetical answer instead of the raw query.

</details>

<a id="rf-q-59"></a>
**59. How do you choose chunk size?**

<details class="qa-answer">
<summary>Show answer</summary>

Empirically on your eval set; balance precision vs context; consider document structure.

</details>

<a id="rf-q-60"></a>
**60. How do you enforce permissions in RAG?**

<details class="qa-answer">
<summary>Show answer</summary>

Store ACL metadata and filter at retrieval time.

</details>

<a id="rf-q-61"></a>
**61. How do you evaluate a RAG system?**

<details class="qa-answer">
<summary>Show answer</summary>

Retrieval (recall@k, MRR, nDCG) and generation (faithfulness, relevance, correctness) separately, then end-to-end and online.

</details>

<a id="rf-q-62"></a>
**62. What is "lost in the middle"?**

<details class="qa-answer">
<summary>Show answer</summary>

Models use information at the start/end of long contexts better than in the middle.

</details>

<a id="rf-q-63"></a>
**63. When would you choose long context over RAG?**

<details class="qa-answer">
<summary>Show answer</summary>

Small, static corpus; whole-document reasoning; latency/cost acceptable.

</details>

<a id="rf-q-64"></a>
**64. What is GraphRAG good for?**

<details class="qa-answer">
<summary>Show answer</summary>

Global/thematic questions and multi-hop relations across a corpus.

</details>


<a id="rf-agents"></a>
## Agents

<a id="rf-q-65"></a>
**65. Workflow vs agent?**

<details class="qa-answer">
<summary>Show answer</summary>

Predefined code paths vs model-directed control flow.

</details>

<a id="rf-q-66"></a>
**66. What is ReAct?**

<details class="qa-answer">
<summary>Show answer</summary>

Interleaving reasoning traces with tool actions and observations.

</details>

<a id="rf-q-67"></a>
**67. How do you stop an agent looping forever?**

<details class="qa-answer">
<summary>Show answer</summary>

Step and cost budgets, loop detection, termination criteria.

</details>

<a id="rf-q-68"></a>
**68. What is MCP?**

<details class="qa-answer">
<summary>Show answer</summary>

An open protocol connecting LLM apps (hosts/clients) to servers that expose tools, resources and prompts.

</details>

<a id="rf-q-69"></a>
**69. How do you defend against indirect prompt injection in agents?**

<details class="qa-answer">
<summary>Show answer</summary>

Treat tool/web content as untrusted data, least privilege, confirmations for side effects, isolation of untrusted content.

</details>

<a id="rf-q-70"></a>
**70. When are multi-agent systems worth it?**

<details class="qa-answer">
<summary>Show answer</summary>

Parallelizable breadth tasks, context isolation; not for tightly coupled tasks where coordination overhead dominates.

</details>

<a id="rf-q-71"></a>
**71. How do you evaluate an agent?**

<details class="qa-answer">
<summary>Show answer</summary>

Task success over many trials in sandboxed environments, plus trajectory metrics (steps, cost, policy violations).

</details>


<a id="rf-evaluation-safety"></a>
## Evaluation & safety

<a id="rf-q-72"></a>
**72. Biases of LLM-as-judge?**

<details class="qa-answer">
<summary>Show answer</summary>

Position, verbosity, self-preference. Mitigate with swaps, rubrics, validation against humans.

</details>

<a id="rf-q-73"></a>
**73. Why are BLEU/ROUGE poor for chat?**

<details class="qa-answer">
<summary>Show answer</summary>

Many valid answers; n-gram overlap doesn't capture correctness or helpfulness.

</details>

<a id="rf-q-74"></a>
**74. How big should an eval set be?**

<details class="qa-answer">
<summary>Show answer</summary>

Big enough that CIs separate the systems you compare; with n=100 the CI is ~±8–10 points, so use more for small deltas.

</details>

<a id="rf-q-75"></a>
**75. How do you detect hallucinations?**

<details class="qa-answer">
<summary>Show answer</summary>

Claim-level verification against sources, self-consistency, uncertainty signals.

</details>

<a id="rf-q-76"></a>
**76. Can prompt injection be fully prevented?**

<details class="qa-answer">
<summary>Show answer</summary>

No; limit blast radius through architecture.

</details>

<a id="rf-q-77"></a>
**77. What goes in a guardrail layer?**

<details class="qa-answer">
<summary>Show answer</summary>

Input classifiers, PII redaction, output validation (schema, toxicity, grounding, policy).

</details>


<a id="rf-production"></a>
## Production

<a id="rf-q-78"></a>
**78. How do you reduce LLM cost by 5×?**

<details class="qa-answer">
<summary>Show answer</summary>

Model routing, prompt caching, shorter context, batching, distillation to a small model.

</details>

<a id="rf-q-79"></a>
**79. What would you monitor in production?**

<details class="qa-answer">
<summary>Show answer</summary>

Latency percentiles, errors, tokens/cost, quality scores, feedback, drift, safety flags.

</details>

<a id="rf-q-80"></a>
**80. How do you roll out a new model version safely?**

<details class="qa-answer">
<summary>Show answer</summary>

Offline evals → shadow → canary → A/B with guardrail metrics → rollout, with rollback ready.

</details>

---

[← Part 17](guide-17-cheat-sheet.md) · [Guide Hub](index.md) · [Part 19 →](guide-19-behavioral-study-plan.md)
