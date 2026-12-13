---
title: "Practice 20.9 — Measuring Quality"
aliases: []
tags: [guide, practice, evaluation]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Practice 20.9 — Measuring Quality

> **🎯 36 practice questions** · Answer out loud before clicking **Show answer** · **Review theory:** [Part 11: Evaluation](../guide-11-evaluation.md)

<a id="q-1"></a>
**1. How do you evaluate an AI agent?**

<details class="qa-answer">
<summary>Show answer</summary>

Measuring whether agents complete tasks reliably, safely and efficiently: task success in realistic sandboxed environments, trajectory quality (tool choice, ordering, wasted steps), policy compliance, cost and latency, and consistency across repeated trials (pass^k). Uses automated graders, LLM judges on transcripts, simulated users, and human review. (see [10.9](../guide-10-agents.md#sec-10-9))

</details>

<a id="q-2"></a>
**2. What does evaluating an LLM involve?**

<details class="qa-answer">
<summary>Show answer</summary>

Assessing model or application outputs against a definition of quality: benchmarks for general capability, task-specific test sets with reference answers or rubrics, deterministic checks, LLM-as-judge, human evaluation, and online product metrics. For applications, eval sets built from real usage matter more than public benchmarks. (see [Part 11](../guide-11-evaluation.md))

</details>

<a id="q-3"></a>
**3. What does observability mean for agents?**

<details class="qa-answer">
<summary>Show answer</summary>

Tracing what agents do in production: every model call, tool call, intermediate reasoning and state change, with tokens, cost, latency, errors and outcomes, so you can replay failed runs, spot loops or drift, measure cost per task, and turn failures into eval cases.

</details>

<a id="q-4"></a>
**4. What is evaluation-driven development?**

<details class="qa-answer">
<summary>Show answer</summary>

Building the eval set and metrics first (like TDD for AI), then iterating on prompts, retrieval, models and tools against it. Each change is accepted only if evals improve without regressions. Error analysis drives what to build next, and production failures are continuously added to the eval set.

</details>

<a id="q-5"></a>
**5. Why does a clear definition of done limit how good an AI system can be?**

<details class="qa-answer">
<summary>Show answer</summary>

Models optimize for whatever we measure or specify. If success is vague, outputs that look plausible pass and real failures slip through; agents also need a checkable finish line to know when to stop. Clear, testable acceptance criteria (rubrics, tests, verifiers) determine what quality you can achieve and measure.

</details>

<a id="q-6"></a>
**6. Which metrics do you use to judge LLM outputs?**

<details class="qa-answer">
<summary>Show answer</summary>

Depends on the task: exact match, F1 or accuracy for closed answers; pass@k and unit tests for code; schema validity and field accuracy for extraction; faithfulness, relevance and correctness for RAG (often judge-scored); rubric scores or pairwise win rate for open-ended generation; plus safety, latency and cost. Validate any LLM judge against human labels.

</details>

<a id="q-7"></a>
**7. What do BLEU, ROUGE and BERTScore measure, and when are they useful?**

<details class="qa-answer">
<summary>Show answer</summary>

*BLEU*: n-gram precision against references with a brevity penalty; classic for machine translation. *ROUGE*: n-gram and longest-common-subsequence recall; classic for summarization. *BERTScore*: similarity of contextual token embeddings, which captures paraphrase better. All need references and correlate weakly with quality for open-ended LLM outputs; use them for regression tracking on constrained tasks, not as the main quality metric for chat.

</details>

<a id="q-8"></a>
**8. How does G-Eval use an LLM as an evaluator?**

<details class="qa-answer">
<summary>Show answer</summary>

An LLM-as-judge framework: give a strong model the task, evaluation criteria and auto-generated evaluation steps (chain of thought), ask for a score on a defined scale, and weight scores by the token probabilities of each score value to get finer-grained results. It correlated better with human judgments than BLEU/ROUGE on summarization and dialogue.

</details>

<a id="q-9"></a>
**9. What are the weaknesses of LLM-as-a-judge, and how do you counter them?**

<details class="qa-answer">
<summary>Show answer</summary>

Using a strong model to grade outputs with rubrics or pairwise comparisons. Scales cheaply. Limitations: position bias, verbosity bias, self-preference, sensitivity to prompt wording, weak judgment in specialized domains, inconsistency across runs, and cost. Mitigate with clear rubrics, swapped orderings, binary or pairwise judgments, reasoning before verdicts, and regular validation against human labels. (see [11.3](../guide-11-evaluation.md#sec-11-3))

</details>

<a id="q-10"></a>
**10. How do you run a sound human evaluation?**

<details class="qa-answer">
<summary>Show answer</summary>

Define clear rubrics with examples; recruit raters with the right expertise; blind them to which system produced each output; randomize order; use pairwise comparisons for subtle differences; collect several ratings per item; measure inter-rater agreement; calibrate raters with gold examples; and size the sample for statistical power.

</details>

<a id="q-11"></a>
**11. How do you red-team an LLM application?**

<details class="qa-answer">
<summary>Show answer</summary>

Adversarially probing a system to find harmful, insecure or policy-violating behavior before attackers or users do. Process: define threat model and harm categories; combine domain experts, security testers and diverse perspectives; use manual attacks plus automated generation of adversarial prompts (jailbreaks, injections, data extraction, tool misuse); log findings by severity; fix; and re-test. Turn findings into regression tests.

</details>

<a id="q-12"></a>
**12. How do you measure hallucination?**

<details class="qa-answer">
<summary>Show answer</summary>

For grounded tasks: extract claims and verify each against the source (NLI models or LLM judges) to compute a faithfulness rate. For open-domain facts: compare with references or retrieved evidence, self-consistency across samples (SelfCheckGPT), and uncertainty signals (token log-probabilities). Report hallucination rate on a labeled eval set by category. (see [11.6](../guide-11-evaluation.md#sec-11-6))

</details>

<a id="q-13"></a>
**13. What is adversarial testing?**

<details class="qa-answer">
<summary>Show answer</summary>

Testing with deliberately difficult or malicious inputs: prompt injections, jailbreaks, perturbations (typos, paraphrases, formatting), out-of-distribution inputs, edge cases, and attempts to extract data or misuse tools. Measures robustness and safety rather than average-case quality.

</details>

<a id="q-14"></a>
**14. How do you build regression tests for an AI app?**

<details class="qa-answer">
<summary>Show answer</summary>

Collect representative and critical cases (core use cases, past bugs, edge cases, safety cases) with expected behaviors; use deterministic assertions where possible (format, required facts, banned content) plus LLM-judge checks with thresholds; run on every change in CI; track pass rates over time; and add every production failure as a new test.

</details>

<a id="q-15"></a>
**15. What do MMLU, HumanEval and GSM8K test, and how much should you trust them?**

<details class="qa-answer">
<summary>Show answer</summary>

MMLU: multiple-choice knowledge across 57 subjects. HumanEval: Python function synthesis graded by unit tests (pass@k). GSM8K: grade-school math word problems. They give comparable general-capability signals but saturate, may be contaminated, are sensitive to prompting format, and don't predict performance on your specific task. Use them for shortlisting, then evaluate on your own data.

</details>

<a id="q-16"></a>
**16. What is benchmark contamination, and how do you detect it?**

<details class="qa-answer">
<summary>Show answer</summary>

Test questions (or close variants) appearing in training data, inflating scores. Guard with n-gram overlap checks against training corpora, held-out private test sets, newly created or time-split questions (after the training cutoff), perturbed or rephrased versions to see if scores drop, and canary strings in published benchmarks.

</details>

<a id="q-17"></a>
**17. Scenario: the new model beats the old one on every benchmark, yet users say it's worse. Why, and what do you do?**

<details class="qa-answer">
<summary>Show answer</summary>

Benchmarks don't reflect your users' tasks: they may be contaminated or saturated, and the model may have changed in ways benchmarks miss (verbosity, tone, refusals, formatting, instruction-following on your prompts, latency). Prompts tuned for the old model may also not transfer. Find it by sampling real complaints, running side-by-side comparisons on production traffic, slicing your own evals by category, and doing error analysis; then re-tune prompts or roll back.

</details>

<a id="q-18"></a>
**18. How do you evaluate a RAG system end to end?**

<details class="qa-answer">
<summary>Show answer</summary>

Labeled set of real questions with reference answers and relevant documents (including unanswerable and multi-hop cases). Measure retrieval (recall@k, MRR, nDCG), generation (faithfulness, answer relevance, correctness, citation accuracy) and end-to-end metrics (latency, cost), then online signals (thumbs, follow-ups, escalations). (see [9.7](../guide-09-rag.md#sec-9-7))

</details>

<a id="q-19"></a>
**19. How do you measure agent quality?**

<details class="qa-answer">
<summary>Show answer</summary>

Task success rate on realistic tasks in sandboxed environments, measured over multiple trials; trajectory metrics (tool accuracy, unnecessary steps, policy violations); efficiency (tokens, cost, time); robustness to perturbations; safety (attempted harmful actions); and human review of samples. Benchmarks like SWE-bench, τ-bench, WebArena and OSWorld give external reference points.

</details>

<a id="q-20"></a>
**20. How would you evaluate a coding agent, and why can SWE-bench scores mislead?**

<details class="qa-answer">
<summary>Show answer</summary>

Evaluate on your own repositories' tasks: hidden tests passing, code review acceptance, regressions introduced, cost and time per task, and human-rated maintainability. SWE-bench can mislead because: tasks come from a small set of popular Python repos likely seen in training (contamination); some tests are weak, so incorrect patches pass; issue descriptions sometimes leak the fix; scaffolding differences and many retries inflate scores; and it doesn't measure code quality, communication or work in your stack. SWE-bench Verified fixed some issues but not all.

</details>

<a id="q-21"></a>
**21. Offline vs online evaluation: what is each good for?**

<details class="qa-answer">
<summary>Show answer</summary>

Offline: run the system on fixed datasets before deployment, reproducibly, with labeled references or judges, for fast iteration and regression gating. Online: measure real usage in production (A/B tests, user feedback, task completion, retention, sampled judge scores) to capture real distribution and value. You need both: offline for safety and speed, online for truth.

</details>

<a id="q-22"></a>
**22. How do you check outputs for factual consistency?**

<details class="qa-answer">
<summary>Show answer</summary>

Claim decomposition plus verification against source documents (NLI entailment models like AlignScore, QA-based methods like QAGS, or LLM judges), computing the share of supported claims. Also check internal consistency across samples and contradiction with known facts.

</details>

<a id="q-23"></a>
**23. How do you evaluate multi-turn conversations?**

<details class="qa-answer">
<summary>Show answer</summary>

Evaluate whole conversations, not single turns: context retention, coherence, consistency, goal completion, handling of topic switches and corrections, and tone. Use scripted or simulated users (LLM personas with goals) to generate conversations at scale, conversation-level rubrics for judges, and human review of samples.

</details>

<a id="q-24"></a>
**24. What is a golden dataset, and how do you maintain one?**

<details class="qa-answer">
<summary>Show answer</summary>

Curated, high-quality examples with verified expected outputs that represent core use cases and known edge cases. They serve as the stable benchmark for regression testing, comparing models and prompts, and validating LLM judges. Version them, keep them out of training data, and refresh them as the product evolves.

</details>

<a id="q-25"></a>
**25. How do you build an eval set without labels and with little expert time?**

<details class="qa-answer">
<summary>Show answer</summary>

Start from real (or realistic) inputs; use an LLM to draft reference answers or rubrics, then have experts review a subset rather than write from scratch; focus expert time on disagreements and high-risk cases; use pairwise preferences (cheaper than absolute labels); write criteria-based checks instead of full reference answers; and grow the set over time from production failures.

</details>

<a id="q-26"></a>
**26. How do you evaluate continuously in production?**

<details class="qa-answer">
<summary>Show answer</summary>

Sample production traffic regularly, run automated judges and checks on it, track scores on dashboards with alerts for drops, add user feedback signals, review flagged cases with humans, add failures to the regression set, and re-run the offline suite whenever models, prompts or data change.

</details>

<a id="q-27"></a>
**27. How do you test outputs for bias?**

<details class="qa-answer">
<summary>Show answer</summary>

Define harms and groups relevant to the use case; build test sets with counterfactual pairs (same input, different demographic attribute) and measure output differences; use bias benchmarks (BBQ, WinoBias) for general signals; measure outcome disparities in decision systems (selection rates, error rates per group); include intersectional groups; and review qualitatively for stereotypes.

</details>

<a id="q-28"></a>
**28. How do you compare two models or prompts with statistical rigor?**

<details class="qa-answer">
<summary>Show answer</summary>

Use the same test items (paired design); multiple samples per item if outputs are stochastic; paired tests (McNemar for binary outcomes, paired bootstrap or Wilcoxon for scores); confidence intervals on the difference; enough items for the expected effect size; correct for multiple comparisons; and report effect size, not just p-values. (see [11.5](../guide-11-evaluation.md#sec-11-5))

</details>

<a id="q-29"></a>
**29. How do you test robustness to input variations?**

<details class="qa-answer">
<summary>Show answer</summary>

Generate perturbations of test inputs (paraphrases, typos, formatting changes, different languages, reordered context, irrelevant additions, adversarial prompts) and measure how much outputs and scores change. Report consistency rates and worst-case performance, not just averages.

</details>

<a id="q-30"></a>
**30. How does evaluating LLM apps differ from evaluating classic ML models?**

<details class="qa-answer">
<summary>Show answer</summary>

Traditional ML: single correct labels, numeric metrics (accuracy, AUC, RMSE), fixed test sets, deterministic outputs. LLM apps: open-ended outputs with many valid answers, need for rubrics and judges, non-determinism, multi-step pipelines to evaluate at each stage, safety and tone dimensions, prompt sensitivity, and third-party models that change underneath you.

</details>

<a id="q-31"></a>
**31. How would you set up evaluation from scratch for a new LLM product?**

<details class="qa-answer">
<summary>Show answer</summary>

(1) Define success criteria with stakeholders. (2) Collect 50–200 realistic inputs, including edge cases. (3) Run the system and do error analysis by reading outputs. (4) Write evaluators for the top failure modes: code checks first, then LLM judges validated against your own labels. (5) Automate runs in CI with dashboards. (6) Add online monitoring and feedback, and feed failures back into the dataset. (see [11.4](../guide-11-evaluation.md#sec-11-4))

</details>

<a id="q-32"></a>
**32. Scenario: your model passes one fairness metric and fails another. How do you decide?**

<details class="qa-answer">
<summary>Show answer</summary>

Some fairness metrics are mathematically incompatible when base rates differ (e.g. calibration vs equalized odds). Decide with stakeholders, legal and affected groups which notion of fairness matches the context and harms (e.g. equal error rates for safety-critical decisions); document the trade-off and rationale; and mitigate the most harmful disparity, monitoring both.

</details>

<a id="q-33"></a>
**33. Scenario: a model that was fair at launch became biased six months later. How should you monitor?**

<details class="qa-answer">
<summary>Show answer</summary>

Monitor outcome metrics per group on production data over time, with alerts on disparity thresholds; track input distribution drift per group; periodically re-run the fairness test suite; collect feedback and appeals by group; and retrain or recalibrate when drift appears. Also check for feedback loops in how training data is collected.

</details>

<a id="q-34"></a>
**34. Scenario: an external auditor can't reproduce your results. How do you make evaluation reproducible?**

<details class="qa-answer">
<summary>Show answer</summary>

Version everything: data snapshots, code, model weights, prompts, configs and random seeds; pin dependencies and model versions; log evaluation runs with inputs, outputs and environment; use deterministic settings where possible; provide containerized evaluation pipelines; and document known sources of non-determinism (GPU kernels, sampling, API model updates).

</details>

<a id="q-35"></a>
**35. How would you organize red-teaming for a chatbot before launch?**

<details class="qa-answer">
<summary>Show answer</summary>

Scope harm categories for the product (harmful content, misinformation, privacy leaks, prompt injection, off-brand behavior, regulated advice); assemble internal and external testers including domain experts; run structured attack campaigns plus automated adversarial generation; track findings by severity in a shared system; fix and retest; set launch criteria (no open critical issues); and convert findings into regression tests and monitoring.

</details>

<a id="q-36"></a>
**36. How do you red-team a multimodal model when text-only tests miss cross-modal attacks?**

<details class="qa-answer">
<summary>Show answer</summary>

Test attacks that hide instructions or harmful requests in images (text rendered in images, typographic attacks, QR codes, steganographic patterns), audio prompts, and combinations where each modality is harmless alone but harmful together. Test OCR-based injection, adversarial perturbations and image-based jailbreaks; evaluate output modalities too (generated images and audio); and use multimodal safety classifiers on both inputs and outputs.

</details>

---

[← 20.8](practice-08-multimodal-voice.md) · [Practice Hub](index.md) · [Guide Hub](../index.md) · [20.10 →](practice-10-safety-governance.md)
