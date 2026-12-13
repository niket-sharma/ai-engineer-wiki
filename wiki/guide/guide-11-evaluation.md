---
title: "Part 11 — Evaluation"
aliases: []
tags: [guide, evaluation]
related: ["[[ab-testing]]", "[[llm-evaluation]]", "[[offline-vs-online-eval]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 11 — Evaluation

> **⏱ ~3 min read** · **Practice:** [Measuring Quality (36 Qs)](practice/practice-09-evaluation.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

> "You can't improve what you don't measure." Evaluation is the single most important skill interviewers probe for applied LLM roles.

<a id="sec-11-1"></a>
## 11.1 Types of evaluation

| Type | Examples | Notes |
|---|---|---|
| Intrinsic | Perplexity, loss | Cheap; weakly correlated with usefulness |
| Benchmarks | MMLU, GPQA, GSM8K, MATH, HumanEval, SWE-bench, HellaSwag, ARC | Comparability; saturate fast; contamination risk |
| Reference-based metrics | Exact match, F1, BLEU, ROUGE, chrF, BERTScore | Good for closed-form tasks; poor for open-ended text |
| **LLM-as-judge** | Pairwise or rubric grading by a strong model | Scales; needs calibration against humans |
| Human evaluation | Expert review, side-by-side preference | Gold standard; slow, expensive, inter-rater variance |
| Online / product | A/B tests, thumbs up/down, task completion, retention, escalation rate | Ground truth of value |
| Arena-style | Chatbot Arena (pairwise votes → Bradley–Terry/Elo ratings) | Captures preference, biased to style |

<!-- crosslink:start -->
**Deep dives:** [[llm-evaluation]]
<!-- crosslink:end -->

<a id="sec-11-2"></a>
## 11.2 Code evaluation: pass@k

Generate $n \ge k$ samples per problem, count $c$ that pass the unit tests. Unbiased estimator:
$$\text{pass@}k = \mathbb{E}\left[1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\right]$$

<a id="sec-11-3"></a>
## 11.3 LLM-as-judge: doing it right

- **Known biases**: position bias (favors first or second), verbosity bias (favors longer), self-preference (favors its own family's outputs), sensitivity to formatting/confidence.
- **Mitigations**: swap positions and average; use specific rubrics with anchored scales; ask for reasoning before the verdict; prefer pairwise comparisons or binary pass/fail checks over 1–10 scores; use a different model family than the one under test.
- **Validate the judge**: measure agreement (accuracy, Cohen's κ, Spearman) against a human-labeled set before trusting it. Re-validate when the judge model changes.
- **Decompose**: separate judges for faithfulness, relevance, tone, safety rather than one "quality" score.

<!-- crosslink:start -->
**Deep dives:** [[llm-evaluation]]
<!-- crosslink:end -->

<a id="sec-11-4"></a>
## 11.4 Building an eval suite for an LLM product

1. **Define success** with stakeholders: what does a good answer look like? Write rubrics.
2. **Collect data**: real logs (sampled and anonymized), edge cases, adversarial cases, failure reports. Start with 50–200 high-quality examples; grow continuously.
3. **Error analysis first**: read outputs, categorize failures (open coding → axial coding), then build targeted evaluators for the top failure categories.
4. **Layered checks**: deterministic assertions (format, JSON validity, banned content, length) → model-based graders → human review on a sample.
5. **Run in CI** on every prompt/model/retrieval change; track metrics over time; gate releases.
6. **Online monitoring**: sample production traffic for judging; correlate with user signals.

<!-- crosslink:start -->
**Deep dives:** [[llm-evaluation]] · [[offline-vs-online-eval]]
<!-- crosslink:end -->

<a id="sec-11-5"></a>
## 11.5 Statistical hygiene

- Report confidence intervals (bootstrap) and run multiple seeds; small eval sets have large error bars (with n=100 and accuracy 80%, the 95% CI is roughly ±8 points).
- Use paired tests (same items for both systems): McNemar for binary, paired bootstrap for scores.
- Watch non-determinism: fix temperature/seed where possible, or average across samples.
- **Contamination checks**: n-gram overlap, canary strings, perturbed/rephrased benchmark versions, held-out private sets, time-split evals (questions after the training cutoff).

<!-- crosslink:start -->
**Deep dives:** [[ab-testing]]
<!-- crosslink:end -->

<a id="sec-11-6"></a>
## 11.6 Hallucination evaluation

- **Types**: intrinsic (contradicts the source) vs extrinsic (unverifiable additions); factual errors vs fabricated citations.
- **Detection**: claim extraction + verification against sources (NLI models or LLM judges), self-consistency across samples (SelfCheckGPT), token-level uncertainty/entropy, retrieval-backed fact-checking.
- **Mitigation**: RAG with citation, "I don't know" allowance, lower temperature for factual tasks, post-hoc verification, fine-tuning on refusals for unknowns, calibration.

---

[← Part 10](guide-10-agents.md) · [Guide Hub](index.md) · [Part 12 →](guide-12-safety-security.md)
