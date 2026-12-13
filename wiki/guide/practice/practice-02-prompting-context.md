---
title: "Practice 20.2 — Prompting and Context"
aliases: []
tags: [guide, practice, prompting]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Practice 20.2 — Prompting and Context

> **🎯 31 practice questions** · Answer out loud before clicking **Show answer** · **Review theory:** [Part 8: Prompt & Context Engineering](../guide-08-prompt-context-engineering.md)

<a id="q-1"></a>
**1. Why does prompt design matter so much in LLM products?**

<details class="qa-answer">
<summary>Show answer</summary>

Designing the instructions, context, examples and output format given to a model to get reliable results. It's the cheapest, fastest lever on quality: changing a prompt takes minutes, while fine-tuning takes days. In production it's treated like code: versioned, tested against evals and reviewed. (see [Part 8](../guide-08-prompt-context-engineering.md))

</details>

<a id="q-2"></a>
**2. Show the difference between zero-shot, one-shot and few-shot prompts with a quick example.**

<details class="qa-answer">
<summary>Show answer</summary>

*Zero-shot*: instruction only ("Classify this review as positive or negative: …"). *One-shot*: one worked example before the input. *Few-shot*: several diverse examples (e.g. 3–5 labeled reviews), which fixes format and edge-case behavior. Examples are powerful signals, so the model will copy their length, style and quirks.

</details>

<a id="q-3"></a>
**3. How is in-context learning different from fine-tuning?**

<details class="qa-answer">
<summary>Show answer</summary>

In-context learning is the model adapting to a task from instructions and examples in the prompt, with no weight updates; it lasts only for that call. Fine-tuning changes the weights with gradient descent, so the behavior persists and no prompt tokens are spent, but it needs data, compute and redeployment.

</details>

<a id="q-4"></a>
**4. When does asking for step-by-step reasoning help, and when is it wasted?**

<details class="qa-answer">
<summary>Show answer</summary>

Asking the model to reason step by step before giving the answer, either with "think step by step" or with few-shot examples that include reasoning. Use it for multi-step math, logic, planning and complex analysis. It adds tokens and latency and helps little on simple lookups. Reasoning models do it natively, so give them goals rather than prescribed steps.

</details>

<a id="q-5"></a>
**5. How does self-consistency use multiple samples to improve accuracy?**

<details class="qa-answer">
<summary>Show answer</summary>

Sample several chain-of-thought answers at non-zero temperature and take the majority final answer. Different reasoning paths make different errors, so voting cancels some of them. It costs N× tokens; agreement rate doubles as a confidence signal.

</details>

<a id="q-6"></a>
**6. What is tree-of-thought prompting, and when is it worth the cost?**

<details class="qa-answer">
<summary>Show answer</summary>

Treat reasoning as a search over partial solutions: the model proposes several next "thoughts", evaluates them (self-scoring or a verifier), and explores promising branches with BFS/DFS or beam search, backtracking from dead ends. Helps on puzzles and planning; expensive.

</details>

<a id="q-7"></a>
**7. Describe the ReAct pattern of interleaving reasoning and actions.**

<details class="qa-answer">
<summary>Show answer</summary>

The model alternates Thought (reasoning about what to do), Action (a tool call such as search), and Observation (the tool result fed back), repeating until it can answer. It grounds reasoning in real information and is the basis of most tool-using agents.

</details>

<a id="q-8"></a>
**8. What does a system prompt control, and what can't it guarantee?**

<details class="qa-answer">
<summary>Show answer</summary>

A privileged instruction block, set by the developer, that defines role, rules, tone, tools and output format for the whole conversation. Models are trained to weight it above user messages (instruction hierarchy), but it isn't a security boundary: assume users can extract or work around it.

</details>

<a id="q-9"></a>
**9. How do you get reliably structured JSON or XML out of a model?**

<details class="qa-answer">
<summary>Show answer</summary>

Prefer native structured-output or JSON-schema modes or constrained decoding. Otherwise: give the exact schema, an example output, clear field descriptions and rules for missing values; use XML tags to separate input sections; prefill the opening brace; set low temperature; then validate and retry with the error.

</details>

<a id="q-10"></a>
**10. What is prompt injection, and which defenses actually help?**

<details class="qa-answer">
<summary>Show answer</summary>

Inputs that try to override the system's instructions: directly from the user ("ignore previous instructions") or indirectly through retrieved documents, web pages, emails or tool outputs. Defenses: treat external content as data and delimit it clearly, least-privilege tools, human confirmation for side effects, input/output classifiers, instruction-hierarchy-trained models, and architectures that isolate untrusted content. No defense is complete, so limit blast radius. (see [12.1](../guide-12-safety-security.md#sec-12-1))

</details>

<a id="q-11"></a>
**11. What are the common jailbreak techniques, and how are models hardened against them?**

<details class="qa-answer">
<summary>Show answer</summary>

Getting a model to produce content it was trained to refuse. Techniques: role-play and persona ("you are DAN"), hypothetical or fictional framing, obfuscation (encodings, other languages, typos), many-shot jailbreaking with long fake dialogues, gradient-optimized adversarial suffixes, and multi-turn escalation. Defenses: safety training, input/output classifiers, monitoring, red-teaming.

</details>

<a id="q-12"></a>
**12. How would you cut a prompt's cost and latency without hurting quality?**

<details class="qa-answer">
<summary>Show answer</summary>

Shorten instructions and remove redundant examples; put stable content first to use prompt caching; retrieve fewer, better chunks; cap output length and request concise formats; use smaller models for simple steps and route only hard ones up; batch offline work; and cache responses for repeated queries. Measure quality on evals after each cut.

</details>

<a id="q-13"></a>
**13. Prompt engineering vs prompt tuning: what's the difference?**

<details class="qa-answer">
<summary>Show answer</summary>

Prompt engineering writes discrete natural-language prompts by hand (or with automated search). Prompt tuning learns continuous "soft prompt" embedding vectors by gradient descent while keeping the model frozen; they aren't human-readable and need model access. (see [6.4](../guide-06-peft.md#sec-6-4))

</details>

<a id="q-14"></a>
**14. What makes a prompt template production-ready?**

<details class="qa-answer">
<summary>Show answer</summary>

A parameterized prompt with placeholders filled at runtime (user input, retrieved docs, date, user profile). Good templates: clear sections with delimiters, escaped or clearly wrapped user content, explicit output format, versioned in source control, unit-tested for rendering and evaluated on a test set before each change.

</details>

<a id="q-15"></a>
**15. How should a stateless model handle a long multi-turn conversation?**

<details class="qa-answer">
<summary>Show answer</summary>

The model is stateless, so resend relevant history each call within a token budget: recent turns verbatim, older turns summarized, durable facts in a memory store, key rules in the system prompt. Rewrite follow-up questions to be standalone before retrieval. Persist conversation state server-side by session ID.

</details>

<a id="q-16"></a>
**16. Does giving the model a persona help? When?**

<details class="qa-answer">
<summary>Show answer</summary>

Assigning a persona ("You are a senior tax accountant"). It sets vocabulary, tone and level of detail and can focus the model on domain conventions. It doesn't add knowledge the model lacks; specific instructions and context matter more than the title.

</details>

<a id="q-17"></a>
**17. How do you break a complex task into a chain of prompts?**

<details class="qa-answer">
<summary>Show answer</summary>

Splitting a task into sequential LLM calls where each output feeds the next (e.g. extract facts → analyze → draft → critique → format). Design: one clear job per step, structured outputs between steps, validation gates between them, and separate evals per step so you can find where quality breaks.

</details>

<a id="q-18"></a>
**18. What's your process for measuring and improving a prompt?**

<details class="qa-answer">
<summary>Show answer</summary>

Build an eval set of real and edge-case inputs with expected outputs or rubrics; score with deterministic checks plus a validated LLM judge; do error analysis on failures; change one thing at a time; compare versions on the same set with confidence intervals; and keep regression cases so fixes don't break old behavior. (see [11.4](../guide-11-evaluation.md#sec-11-4))

</details>

<a id="q-19"></a>
**19. How can a model be used to write or improve prompts?**

<details class="qa-answer">
<summary>Show answer</summary>

Prompts that instruct a model to write or improve other prompts: e.g. "Here is a task description and failing examples; write a better system prompt." Used for prompt bootstrapping and automated prompt optimization (APE, OPRO, DSPy optimizers), which need a metric and dataset to judge candidates.

</details>

<a id="q-20"></a>
**20. What are typical ways prompts fail, and how do you debug them?**

<details class="qa-answer">
<summary>Show answer</summary>

Ambiguous instructions, conflicting rules, examples the model over-copies, important instructions buried in the middle, missing context, format drift, and the model guessing instead of saying it doesn't know. Debug by reading many outputs, isolating failing cases, asking the model to explain its interpretation, simplifying the prompt, and testing each change on the eval set.

</details>

<a id="q-21"></a>
**21. How do you make a prompt hold up against edge cases and hostile input?**

<details class="qa-answer">
<summary>Show answer</summary>

Enumerate edge cases (empty input, very long input, other languages, off-topic, malicious) and add them to the test set; give explicit instructions for each (refuse, ask for clarification, default value); wrap user input in delimiters; validate outputs; and add input classifiers for abuse and injection.

</details>

<a id="q-22"></a>
**22. Why do models miss information placed in the middle of long prompts?**

<details class="qa-answer">
<summary>Show answer</summary>

Models use information at the beginning and end of long contexts better than information in the middle (Liu et al., 2023), giving a U-shaped accuracy curve. Mitigate by putting key instructions at the start and the question at the end, ranking retrieved chunks so the best are at the edges, and sending less context.

</details>

<a id="q-23"></a>
**23. Why do production systems need output parsers?**

<details class="qa-answer">
<summary>Show answer</summary>

Code that turns raw model text into typed data (JSON → Pydantic objects, extracting code blocks, enums) and validates it. LLM output is probabilistic, so parsers catch malformed or missing fields and trigger retries or repair, keeping downstream systems safe.

</details>

<a id="q-24"></a>
**24. What changes when your prompts must work in many languages?**

<details class="qa-answer">
<summary>Show answer</summary>

Tell the model which language to respond in (often "respond in the user's language"); keep instructions in English if the model follows English best, but give in-language examples; watch tokenization cost for non-Latin scripts; use multilingual embedding models for retrieval; and evaluate per language with native speakers or translated test sets.

</details>

<a id="q-25"></a>
**25. Scenario: few-shot results vary a lot between near-identical inputs. How do you stabilize them?**

<details class="qa-answer">
<summary>Show answer</summary>

Lower temperature; use more diverse, representative and consistently formatted examples; dynamically select examples most similar to each input (retrieval-based few-shot); add explicit decision rules for borderline cases; constrain the output format; and use self-consistency voting for critical decisions.

</details>

<a id="q-26"></a>
**26. Scenario: small wording changes flip your LLM classifier's labels. What do you do?**

<details class="qa-answer">
<summary>Show answer</summary>

Measure it by testing paraphrased prompts. Then: define labels precisely with examples, use structured output with enum labels, ensemble over several prompt variants, calibrate thresholds on a labeled set, use a stronger model, or fine-tune a small classifier, which is far more stable than prompting for high-volume classification.

</details>

<a id="q-27"></a>
**27. Scenario: users are extracting business rules from your system prompt. How do you protect them?**

<details class="qa-answer">
<summary>Show answer</summary>

Assume system prompts are extractable. Move sensitive logic out of the prompt into code and tools (the model calls a pricing function instead of reading pricing rules), keep secrets out entirely, add output filters that detect large overlaps with the system prompt, monitor for extraction attempts, and add instructions not to reveal it as a soft layer only.

</details>

<a id="q-28"></a>
**28. Scenario: an injection attack makes your agent print its system prompt. How do you defend it?**

<details class="qa-answer">
<summary>Show answer</summary>

Same principle: nothing secret in the prompt. Then: delimit untrusted content and label it as data, use models trained on instruction hierarchy, filter tool outputs for instruction-like text, detect and block outputs that reproduce the system prompt, restrict which tools can send data externally, and red-team with injection test suites.

</details>

<a id="q-29"></a>
**29. Scenario: chain-of-thought isn't improving accuracy. What do you check?**

<details class="qa-answer">
<summary>Show answer</summary>

Check whether the model is too small (CoT gains are weak in small models) or is a reasoning model already (explicit CoT can hurt). Make sure the answer is extracted only after the reasoning; give worked examples that show the right decomposition; add self-consistency voting; check that the task actually needs reasoning versus missing knowledge (then add context); and verify errors aren't from the answer parser.

</details>

<a id="q-30"></a>
**30. Scenario: quality is fine in English but poor in other languages. How do you fix it?**

<details class="qa-answer">
<summary>Show answer</summary>

Measure per-language quality first. Choose a model with strong multilingual training; use multilingual embeddings and per-language indexes or translations for retrieval; add in-language few-shot examples; consider translate → process → translate-back for low-resource languages; localize safety filters; and build per-language eval sets.

</details>

<a id="q-31"></a>
**31. Scenario: zero-shot transfer from English to other languages underperforms. What would you try?**

<details class="qa-answer">
<summary>Show answer</summary>

Add even a small amount of target-language labeled or synthetic (machine-translated) data; few-shot in the target language; translate-train or translate-test; continue pretraining on target-language text if you own the model; and check that tokenization isn't badly fragmenting the target script.

</details>

---

[← 20.1](practice-01-core-llm.md) · [Practice Hub](index.md) · [Guide Hub](../index.md) · [20.3 →](practice-03-fine-tuning-alignment.md)
