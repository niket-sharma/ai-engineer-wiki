---
title: "Measuring Quality & Evaluation Q&A"
tags: [qa, evaluation, rag-evaluation, agent-evaluation, ab-testing]
related: ["[[llm-evaluation]]", "[[rag-evaluation]]", "[[agent-evaluation]]", "[[offline-vs-online-eval]]", "[[ab-testing]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
last_updated: 2026-12-13
---

# Measuring Quality & Evaluation Q&A

> Imported from `raw/guide/ai-engineering-interview-revision-guide.md` (Section 20.9). For collapsible flashcards, see [[practice-09-evaluation]].

---

## L1 — Foundations & Recall

### Q2. What does evaluating an LLM involve?

**A:** Assessing model or application outputs against a definition of quality: benchmarks for general capability, task-specific test sets with reference answers or rubrics, deterministic checks, LLM-as-judge, human evaluation, and online product metrics. For applications, eval sets built from real usage matter more than public benchmarks. (see [[guide-11-evaluation]])

---

### Q3. What does observability mean for agents?

**A:** Tracing what agents do in production: every model call, tool call, intermediate reasoning and state change, with tokens, cost, latency, errors and outcomes, so you can replay failed runs, spot loops or drift, measure cost per task, and turn failures into eval cases.

---

### Q4. What is evaluation-driven development?

**A:** Building the eval set and metrics first (like TDD for AI), then iterating on prompts, retrieval, models and tools against it. Each change is accepted only if evals improve without regressions. Error analysis drives what to build next, and production failures are continuously added to the eval set.

---

### Q9. What are the weaknesses of LLM-as-a-judge, and how do you counter them?

**A:** Using a strong model to grade outputs with rubrics or pairwise comparisons. Scales cheaply. Limitations: position bias, verbosity bias, self-preference, sensitivity to prompt wording, weak judgment in specialized domains, inconsistency across runs, and cost. Mitigate with clear rubrics, swapped orderings, binary or pairwise judgments, reasoning before verdicts, and regular validation against human labels. (see [[guide-11-evaluation#sec-11-3]])

---

### Q13. What is adversarial testing?

**A:** Testing with deliberately difficult or malicious inputs: prompt injections, jailbreaks, perturbations (typos, paraphrases, formatting), out-of-distribution inputs, edge cases, and attempts to extract data or misuse tools. Measures robustness and safety rather than average-case quality.

---

### Q16. What is benchmark contamination, and how do you detect it?

**A:** Test questions (or close variants) appearing in training data, inflating scores. Guard with n-gram overlap checks against training corpora, held-out private test sets, newly created or time-split questions (after the training cutoff), perturbed or rephrased versions to see if scores drop, and canary strings in published benchmarks.

---

### Q24. What is a golden dataset, and how do you maintain one?

**A:** Curated, high-quality examples with verified expected outputs that represent core use cases and known edge cases. They serve as the stable benchmark for regression testing, comparing models and prompts, and validating LLM judges. Version them, keep them out of training data, and refresh them as the product evolves.

---

---

## L2 — Applied & Mechanism

### Q1. How do you evaluate an AI agent?

**A:** Measuring whether agents complete tasks reliably, safely and efficiently: task success in realistic sandboxed environments, trajectory quality (tool choice, ordering, wasted steps), policy compliance, cost and latency, and consistency across repeated trials (pass^k). Uses automated graders, LLM judges on transcripts, simulated users, and human review. (see [[guide-10-agents#sec-10-9]])

---

### Q5. Why does a clear definition of done limit how good an AI system can be?

**A:** Models optimize for whatever we measure or specify. If success is vague, outputs that look plausible pass and real failures slip through; agents also need a checkable finish line to know when to stop. Clear, testable acceptance criteria (rubrics, tests, verifiers) determine what quality you can achieve and measure.

---

### Q6. Which metrics do you use to judge LLM outputs?

**A:** Depends on the task: exact match, F1 or accuracy for closed answers; pass@k and unit tests for code; schema validity and field accuracy for extraction; faithfulness, relevance and correctness for RAG (often judge-scored); rubric scores or pairwise win rate for open-ended generation; plus safety, latency and cost. Validate any LLM judge against human labels.

---

### Q7. What do BLEU, ROUGE and BERTScore measure, and when are they useful?

**A:** *BLEU*: n-gram precision against references with a brevity penalty; classic for machine translation. *ROUGE*: n-gram and longest-common-subsequence recall; classic for summarization. *BERTScore*: similarity of contextual token embeddings, which captures paraphrase better. All need references and correlate weakly with quality for open-ended LLM outputs; use them for regression tracking on constrained tasks, not as the main quality metric for chat.

---

### Q8. How does G-Eval use an LLM as an evaluator?

**A:** An LLM-as-judge framework: give a strong model the task, evaluation criteria and auto-generated evaluation steps (chain of thought), ask for a score on a defined scale, and weight scores by the token probabilities of each score value to get finer-grained results. It correlated better with human judgments than BLEU/ROUGE on summarization and dialogue.

---

### Q10. How do you run a sound human evaluation?

**A:** Define clear rubrics with examples; recruit raters with the right expertise; blind them to which system produced each output; randomize order; use pairwise comparisons for subtle differences; collect several ratings per item; measure inter-rater agreement; calibrate raters with gold examples; and size the sample for statistical power.

---

### Q11. How do you red-team an LLM application?

**A:** Adversarially probing a system to find harmful, insecure or policy-violating behavior before attackers or users do. Process: define threat model and harm categories; combine domain experts, security testers and diverse perspectives; use manual attacks plus automated generation of adversarial prompts (jailbreaks, injections, data extraction, tool misuse); log findings by severity; fix; and re-test. Turn findings into regression tests.

---

### Q12. How do you measure hallucination?

**A:** For grounded tasks: extract claims and verify each against the source (NLI models or LLM judges) to compute a faithfulness rate. For open-domain facts: compare with references or retrieved evidence, self-consistency across samples (SelfCheckGPT), and uncertainty signals (token log-probabilities). Report hallucination rate on a labeled eval set by category. (see [[guide-11-evaluation#sec-11-6]])

---

### Q14. How do you build regression tests for an AI app?

**A:** Collect representative and critical cases (core use cases, past bugs, edge cases, safety cases) with expected behaviors; use deterministic assertions where possible (format, required facts, banned content) plus LLM-judge checks with thresholds; run on every change in CI; track pass rates over time; and add every production failure as a new test.

---

### Q15. What do MMLU, HumanEval and GSM8K test, and how much should you trust them?

**A:** MMLU: multiple-choice knowledge across 57 subjects. HumanEval: Python function synthesis graded by unit tests (pass@k). GSM8K: grade-school math word problems. They give comparable general-capability signals but saturate, may be contaminated, are sensitive to prompting format, and don't predict performance on your specific task. Use them for shortlisting, then evaluate on your own data.

---

### Q18. How do you evaluate a RAG system end to end?

**A:** Labeled set of real questions with reference answers and relevant documents (including unanswerable and multi-hop cases). Measure retrieval (recall@k, MRR, nDCG), generation (faithfulness, answer relevance, correctness, citation accuracy) and end-to-end metrics (latency, cost), then online signals (thumbs, follow-ups, escalations). (see [[guide-09-rag#sec-9-7]])

---

### Q19. How do you measure agent quality?

**A:** Task success rate on realistic tasks in sandboxed environments, measured over multiple trials; trajectory metrics (tool accuracy, unnecessary steps, policy violations); efficiency (tokens, cost, time); robustness to perturbations; safety (attempted harmful actions); and human review of samples. Benchmarks like SWE-bench, τ-bench, WebArena and OSWorld give external reference points.

---

### Q20. How would you evaluate a coding agent, and why can SWE-bench scores mislead?

**A:** Evaluate on your own repositories' tasks: hidden tests passing, code review acceptance, regressions introduced, cost and time per task, and human-rated maintainability. SWE-bench can mislead because: tasks come from a small set of popular Python repos likely seen in training (contamination); some tests are weak, so incorrect patches pass; issue descriptions sometimes leak the fix; scaffolding differences and many retries inflate scores; and it doesn't measure code quality, communication or work in your stack. SWE-bench Verified fixed some issues but not all.

---

### Q21. Offline vs online evaluation: what is each good for?

**A:** Offline: run the system on fixed datasets before deployment, reproducibly, with labeled references or judges, for fast iteration and regression gating. Online: measure real usage in production (A/B tests, user feedback, task completion, retention, sampled judge scores) to capture real distribution and value. You need both: offline for safety and speed, online for truth.

---

### Q22. How do you check outputs for factual consistency?

**A:** Claim decomposition plus verification against source documents (NLI entailment models like AlignScore, QA-based methods like QAGS, or LLM judges), computing the share of supported claims. Also check internal consistency across samples and contradiction with known facts.

---

### Q23. How do you evaluate multi-turn conversations?

**A:** Evaluate whole conversations, not single turns: context retention, coherence, consistency, goal completion, handling of topic switches and corrections, and tone. Use scripted or simulated users (LLM personas with goals) to generate conversations at scale, conversation-level rubrics for judges, and human review of samples.

---

### Q25. How do you build an eval set without labels and with little expert time?

**A:** Start from real (or realistic) inputs; use an LLM to draft reference answers or rubrics, then have experts review a subset rather than write from scratch; focus expert time on disagreements and high-risk cases; use pairwise preferences (cheaper than absolute labels); write criteria-based checks instead of full reference answers; and grow the set over time from production failures.

---

### Q26. How do you evaluate continuously in production?

**A:** Sample production traffic regularly, run automated judges and checks on it, track scores on dashboards with alerts for drops, add user feedback signals, review flagged cases with humans, add failures to the regression set, and re-run the offline suite whenever models, prompts or data change.

---

### Q27. How do you test outputs for bias?

**A:** Define harms and groups relevant to the use case; build test sets with counterfactual pairs (same input, different demographic attribute) and measure output differences; use bias benchmarks (BBQ, WinoBias) for general signals; measure outcome disparities in decision systems (selection rates, error rates per group); include intersectional groups; and review qualitatively for stereotypes.

---

### Q28. How do you compare two models or prompts with statistical rigor?

**A:** Use the same test items (paired design); multiple samples per item if outputs are stochastic; paired tests (McNemar for binary outcomes, paired bootstrap or Wilcoxon for scores); confidence intervals on the difference; enough items for the expected effect size; correct for multiple comparisons; and report effect size, not just p-values. (see [[guide-11-evaluation#sec-11-5]])

---

### Q29. How do you test robustness to input variations?

**A:** Generate perturbations of test inputs (paraphrases, typos, formatting changes, different languages, reordered context, irrelevant additions, adversarial prompts) and measure how much outputs and scores change. Report consistency rates and worst-case performance, not just averages.

---

### Q30. How does evaluating LLM apps differ from evaluating classic ML models?

**A:** Traditional ML: single correct labels, numeric metrics (accuracy, AUC, RMSE), fixed test sets, deterministic outputs. LLM apps: open-ended outputs with many valid answers, need for rubrics and judges, non-determinism, multi-step pipelines to evaluate at each stage, safety and tone dimensions, prompt sensitivity, and third-party models that change underneath you.

---

### Q31. How would you set up evaluation from scratch for a new LLM product?

**A:** (1) Define success criteria with stakeholders. (2) Collect 50–200 realistic inputs, including edge cases. (3) Run the system and do error analysis by reading outputs. (4) Write evaluators for the top failure modes: code checks first, then LLM judges validated against your own labels. (5) Automate runs in CI with dashboards. (6) Add online monitoring and feedback, and feed failures back into the dataset. (see [[guide-11-evaluation#sec-11-4]])

---

### Q35. How would you organize red-teaming for a chatbot before launch?

**A:** Scope harm categories for the product (harmful content, misinformation, privacy leaks, prompt injection, off-brand behavior, regulated advice); assemble internal and external testers including domain experts; run structured attack campaigns plus automated adversarial generation; track findings by severity in a shared system; fix and retest; set launch criteria (no open critical issues); and convert findings into regression tests and monitoring.

---

### Q36. How do you red-team a multimodal model when text-only tests miss cross-modal attacks?

**A:** Test attacks that hide instructions or harmful requests in images (text rendered in images, typographic attacks, QR codes, steganographic patterns), audio prompts, and combinations where each modality is harmless alone but harmful together. Test OCR-based injection, adversarial perturbations and image-based jailbreaks; evaluate output modalities too (generated images and audio); and use multimodal safety classifiers on both inputs and outputs.

---

---

## L3 — Scenarios & System Design

### Q17. Scenario: the new model beats the old one on every benchmark, yet users say it's worse. Why, and what do you do?

**A:** Benchmarks don't reflect your users' tasks: they may be contaminated or saturated, and the model may have changed in ways benchmarks miss (verbosity, tone, refusals, formatting, instruction-following on your prompts, latency). Prompts tuned for the old model may also not transfer. Find it by sampling real complaints, running side-by-side comparisons on production traffic, slicing your own evals by category, and doing error analysis; then re-tune prompts or roll back.

---

### Q32. Scenario: your model passes one fairness metric and fails another. How do you decide?

**A:** Some fairness metrics are mathematically incompatible when base rates differ (e.g. calibration vs equalized odds). Decide with stakeholders, legal and affected groups which notion of fairness matches the context and harms (e.g. equal error rates for safety-critical decisions); document the trade-off and rationale; and mitigate the most harmful disparity, monitoring both.

---

### Q33. Scenario: a model that was fair at launch became biased six months later. How should you monitor?

**A:** Monitor outcome metrics per group on production data over time, with alerts on disparity thresholds; track input distribution drift per group; periodically re-run the fairness test suite; collect feedback and appeals by group; and retrain or recalibrate when drift appears. Also check for feedback loops in how training data is collected.

---

### Q34. Scenario: an external auditor can't reproduce your results. How do you make evaluation reproducible?

**A:** Version everything: data snapshots, code, model weights, prompts, configs and random seeds; pin dependencies and model versions; log evaluation runs with inputs, outputs and environment; use deterministic settings where possible; provide containerized evaluation pipelines; and document known sources of non-determinism (GPU kernels, sampling, API model updates).

---
