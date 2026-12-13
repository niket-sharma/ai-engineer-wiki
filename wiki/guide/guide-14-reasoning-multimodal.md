---
title: "Part 14 — Reasoning Models & Multimodality (Briefing)"
aliases: []
tags: [guide, reasoning, multimodal]
related: ["[[chain-of-thought]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 14 — Reasoning Models & Multimodality (Briefing)

> **⏱ ~2 min read** · **Practice:** [Vision, Speech and Multimodal (51 Qs)](practice/practice-08-multimodal-voice.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-14-1"></a>
## 14.1 Reasoning / "thinking" models

- Trade **test-time compute** for accuracy: produce long internal chains of thought before answering.
- Trained mainly with RL on verifiable tasks (RLVR, GRPO-style) on top of strong base models, plus distillation.
- **Test-time scaling methods**: longer thinking budgets, parallel sampling + voting/verifier (best-of-N), search guided by process reward models, sequential revision.
- **Engineering implications**: higher latency and token cost; set thinking budgets; avoid over-prescriptive step-by-step prompts; use them for planning, math, code, and complex analysis rather than simple lookups.
- Open questions: faithfulness of the visible chain of thought, overthinking on easy problems.

<!-- crosslink:start -->
**Deep dives:** [[chain-of-thought]]
<!-- crosslink:end -->

<a id="sec-14-2"></a>
## 14.2 Multimodal models

- **Vision-language models**: an image encoder (ViT, often CLIP/SigLIP-pretrained) produces patch embeddings → projector (MLP or Q-Former / cross-attention) → LLM. Trained in stages: align the projector, then instruction-tune end-to-end.
- **CLIP**: contrastive image–text pretraining; enables zero-shot classification and image embeddings for retrieval.
- **Native multimodal** models tokenize images/audio directly and are trained jointly.
- **Document AI**: VLMs now often beat OCR pipelines for complex layouts; ColPali-style retrieval embeds page images directly.
- **Speech**: ASR (Whisper-style encoder–decoder), TTS, and speech-to-speech models for voice agents (latency budget is critical: aim for < ~800 ms turn-taking).
- **Diffusion** (for completeness): learn to reverse a noising process; latent diffusion (Stable Diffusion) works in a VAE latent space; classifier-free guidance trades diversity for prompt adherence. Diffusion transformers (DiT) replace U-Nets.

---

[← Part 13](guide-13-llmops.md) · [Guide Hub](index.md) · [Part 15 →](guide-15-system-design.md)
