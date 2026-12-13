---
title: "Prompting & Context Engineering Q&A"
tags: [qa, prompting, context-engineering, structured-output]
related: ["[[prompt-engineering]]", "[[chain-of-thought]]", "[[structured-output]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
last_updated: 2026-12-13
---

# Prompting & Context Engineering Q&A

> Imported from `raw/guide/ai-engineering-interview-revision-guide.md` (Section 20.2). For collapsible flashcards, see [[practice-02-prompting-context]].

---

## L1 — Foundations & Recall

### Q6. What is tree-of-thought prompting, and when is it worth the cost?

**A:** Treat reasoning as a search over partial solutions: the model proposes several next "thoughts", evaluates them (self-scoring or a verifier), and explores promising branches with BFS/DFS or beam search, backtracking from dead ends. Helps on puzzles and planning; expensive.

---

### Q8. What does a system prompt control, and what can't it guarantee?

**A:** A privileged instruction block, set by the developer, that defines role, rules, tone, tools and output format for the whole conversation. Models are trained to weight it above user messages (instruction hierarchy), but it isn't a security boundary: assume users can extract or work around it.

---

### Q10. What is prompt injection, and which defenses actually help?

**A:** Inputs that try to override the system's instructions: directly from the user ("ignore previous instructions") or indirectly through retrieved documents, web pages, emails or tool outputs. Defenses: treat external content as data and delimit it clearly, least-privilege tools, human confirmation for side effects, input/output classifiers, instruction-hierarchy-trained models, and architectures that isolate untrusted content. No defense is complete, so limit blast radius. (see [[guide-12-safety-security#sec-12-1]])

---

### Q11. What are the common jailbreak techniques, and how are models hardened against them?

**A:** Getting a model to produce content it was trained to refuse. Techniques: role-play and persona ("you are DAN"), hypothetical or fictional framing, obfuscation (encodings, other languages, typos), many-shot jailbreaking with long fake dialogues, gradient-optimized adversarial suffixes, and multi-turn escalation. Defenses: safety training, input/output classifiers, monitoring, red-teaming.

---

### Q20. What are typical ways prompts fail, and how do you debug them?

**A:** Ambiguous instructions, conflicting rules, examples the model over-copies, important instructions buried in the middle, missing context, format drift, and the model guessing instead of saying it doesn't know. Debug by reading many outputs, isolating failing cases, asking the model to explain its interpretation, simplifying the prompt, and testing each change on the eval set.

---

---

## L2 — Applied & Mechanism

### Q1. Why does prompt design matter so much in LLM products?

**A:** Designing the instructions, context, examples and output format given to a model to get reliable results. It's the cheapest, fastest lever on quality: changing a prompt takes minutes, while fine-tuning takes days. In production it's treated like code: versioned, tested against evals and reviewed. (see [[guide-08-prompt-context-engineering]])

---

### Q2. Show the difference between zero-shot, one-shot and few-shot prompts with a quick example.

**A:** *Zero-shot*: instruction only ("Classify this review as positive or negative: …"). *One-shot*: one worked example before the input. *Few-shot*: several diverse examples (e.g. 3–5 labeled reviews), which fixes format and edge-case behavior. Examples are powerful signals, so the model will copy their length, style and quirks.

---

### Q3. How is in-context learning different from fine-tuning?

**A:** In-context learning is the model adapting to a task from instructions and examples in the prompt, with no weight updates; it lasts only for that call. Fine-tuning changes the weights with gradient descent, so the behavior persists and no prompt tokens are spent, but it needs data, compute and redeployment.

---

### Q4. When does asking for step-by-step reasoning help, and when is it wasted?

**A:** Asking the model to reason step by step before giving the answer, either with "think step by step" or with few-shot examples that include reasoning. Use it for multi-step math, logic, planning and complex analysis. It adds tokens and latency and helps little on simple lookups. Reasoning models do it natively, so give them goals rather than prescribed steps.

---

### Q5. How does self-consistency use multiple samples to improve accuracy?

**A:** Sample several chain-of-thought answers at non-zero temperature and take the majority final answer. Different reasoning paths make different errors, so voting cancels some of them. It costs N× tokens; agreement rate doubles as a confidence signal.

---

### Q7. Describe the ReAct pattern of interleaving reasoning and actions.

**A:** The model alternates Thought (reasoning about what to do), Action (a tool call such as search), and Observation (the tool result fed back), repeating until it can answer. It grounds reasoning in real information and is the basis of most tool-using agents.

---

### Q9. How do you get reliably structured JSON or XML out of a model?

**A:** Prefer native structured-output or JSON-schema modes or constrained decoding. Otherwise: give the exact schema, an example output, clear field descriptions and rules for missing values; use XML tags to separate input sections; prefill the opening brace; set low temperature; then validate and retry with the error.

---

### Q12. How would you cut a prompt's cost and latency without hurting quality?

**A:** Shorten instructions and remove redundant examples; put stable content first to use prompt caching; retrieve fewer, better chunks; cap output length and request concise formats; use smaller models for simple steps and route only hard ones up; batch offline work; and cache responses for repeated queries. Measure quality on evals after each cut.

---

### Q13. Prompt engineering vs prompt tuning: what's the difference?

**A:** Prompt engineering writes discrete natural-language prompts by hand (or with automated search). Prompt tuning learns continuous "soft prompt" embedding vectors by gradient descent while keeping the model frozen; they aren't human-readable and need model access. (see [[guide-06-peft#sec-6-4]])

---

### Q14. What makes a prompt template production-ready?

**A:** A parameterized prompt with placeholders filled at runtime (user input, retrieved docs, date, user profile). Good templates: clear sections with delimiters, escaped or clearly wrapped user content, explicit output format, versioned in source control, unit-tested for rendering and evaluated on a test set before each change.

---

### Q15. How should a stateless model handle a long multi-turn conversation?

**A:** The model is stateless, so resend relevant history each call within a token budget: recent turns verbatim, older turns summarized, durable facts in a memory store, key rules in the system prompt. Rewrite follow-up questions to be standalone before retrieval. Persist conversation state server-side by session ID.

---

### Q16. Does giving the model a persona help? When?

**A:** Assigning a persona ("You are a senior tax accountant"). It sets vocabulary, tone and level of detail and can focus the model on domain conventions. It doesn't add knowledge the model lacks; specific instructions and context matter more than the title.

---

### Q17. How do you break a complex task into a chain of prompts?

**A:** Splitting a task into sequential LLM calls where each output feeds the next (e.g. extract facts → analyze → draft → critique → format). Design: one clear job per step, structured outputs between steps, validation gates between them, and separate evals per step so you can find where quality breaks.

---

### Q18. What's your process for measuring and improving a prompt?

**A:** Build an eval set of real and edge-case inputs with expected outputs or rubrics; score with deterministic checks plus a validated LLM judge; do error analysis on failures; change one thing at a time; compare versions on the same set with confidence intervals; and keep regression cases so fixes don't break old behavior. (see [[guide-11-evaluation#sec-11-4]])

---

### Q19. How can a model be used to write or improve prompts?

**A:** Prompts that instruct a model to write or improve other prompts: e.g. "Here is a task description and failing examples; write a better system prompt." Used for prompt bootstrapping and automated prompt optimization (APE, OPRO, DSPy optimizers), which need a metric and dataset to judge candidates.

---

### Q21. How do you make a prompt hold up against edge cases and hostile input?

**A:** Enumerate edge cases (empty input, very long input, other languages, off-topic, malicious) and add them to the test set; give explicit instructions for each (refuse, ask for clarification, default value); wrap user input in delimiters; validate outputs; and add input classifiers for abuse and injection.

---

### Q22. Why do models miss information placed in the middle of long prompts?

**A:** Models use information at the beginning and end of long contexts better than information in the middle (Liu et al., 2023), giving a U-shaped accuracy curve. Mitigate by putting key instructions at the start and the question at the end, ranking retrieved chunks so the best are at the edges, and sending less context.

---

### Q23. Why do production systems need output parsers?

**A:** Code that turns raw model text into typed data (JSON → Pydantic objects, extracting code blocks, enums) and validates it. LLM output is probabilistic, so parsers catch malformed or missing fields and trigger retries or repair, keeping downstream systems safe.

---

### Q24. What changes when your prompts must work in many languages?

**A:** Tell the model which language to respond in (often "respond in the user's language"); keep instructions in English if the model follows English best, but give in-language examples; watch tokenization cost for non-Latin scripts; use multilingual embedding models for retrieval; and evaluate per language with native speakers or translated test sets.

---

---

## L3 — Scenarios & System Design

### Q25. Scenario: few-shot results vary a lot between near-identical inputs. How do you stabilize them?

**A:** Lower temperature; use more diverse, representative and consistently formatted examples; dynamically select examples most similar to each input (retrieval-based few-shot); add explicit decision rules for borderline cases; constrain the output format; and use self-consistency voting for critical decisions.

---

### Q26. Scenario: small wording changes flip your LLM classifier's labels. What do you do?

**A:** Measure it by testing paraphrased prompts. Then: define labels precisely with examples, use structured output with enum labels, ensemble over several prompt variants, calibrate thresholds on a labeled set, use a stronger model, or fine-tune a small classifier, which is far more stable than prompting for high-volume classification.

---

### Q27. Scenario: users are extracting business rules from your system prompt. How do you protect them?

**A:** Assume system prompts are extractable. Move sensitive logic out of the prompt into code and tools (the model calls a pricing function instead of reading pricing rules), keep secrets out entirely, add output filters that detect large overlaps with the system prompt, monitor for extraction attempts, and add instructions not to reveal it as a soft layer only.

---

### Q28. Scenario: an injection attack makes your agent print its system prompt. How do you defend it?

**A:** Same principle: nothing secret in the prompt. Then: delimit untrusted content and label it as data, use models trained on instruction hierarchy, filter tool outputs for instruction-like text, detect and block outputs that reproduce the system prompt, restrict which tools can send data externally, and red-team with injection test suites.

---

### Q29. Scenario: chain-of-thought isn't improving accuracy. What do you check?

**A:** Check whether the model is too small (CoT gains are weak in small models) or is a reasoning model already (explicit CoT can hurt). Make sure the answer is extracted only after the reasoning; give worked examples that show the right decomposition; add self-consistency voting; check that the task actually needs reasoning versus missing knowledge (then add context); and verify errors aren't from the answer parser.

---

### Q30. Scenario: quality is fine in English but poor in other languages. How do you fix it?

**A:** Measure per-language quality first. Choose a model with strong multilingual training; use multilingual embeddings and per-language indexes or translations for retrieval; add in-language few-shot examples; consider translate → process → translate-back for low-resource languages; localize safety filters; and build per-language eval sets.

---

### Q31. Scenario: zero-shot transfer from English to other languages underperforms. What would you try?

**A:** Add even a small amount of target-language labeled or synthetic (machine-translated) data; few-shot in the target language; translate-train or translate-test; continue pretraining on target-language text if you own the model; and check that tokenization isn't badly fragmenting the target script.

---
