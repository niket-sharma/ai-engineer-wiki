---
title: "Practice 20.14 — Judgment and Behavioral"
aliases: []
tags: [guide, practice, behavioral]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Practice 20.14 — Judgment and Behavioral

> **🎯 22 practice questions** · Answer out loud before clicking **Show answer** · **Review theory:** [Part 19: Behavioral Prep & Study Plan](../guide-19-behavioral-study-plan.md)

For these, interviewers look for judgment: clear reasoning, trade-offs, measurement, and honest communication. Use STAR (Situation, Task, Action, Result) for "tell me about a time" questions and quantify results. (see [19.1](../guide-19-behavioral-study-plan.md#sec-19-1))

<a id="q-1"></a>
**1. How would you describe AI engineering, and how is it different from ML engineering?**

<details class="qa-answer">
<summary>Show answer</summary>

AI engineering builds products on top of foundation models: prompting, RAG, agents, tool integration, evaluation, guardrails, cost and latency optimization, and LLMOps. ML engineering traditionally centers on training and deploying your own models: data pipelines, feature engineering, training, model serving, and monitoring numeric metrics. The skills overlap, but AI engineering starts from a capable pretrained model and focuses on adaptation, evaluation of open-ended outputs, and system design around a probabilistic component.

</details>

<a id="q-2"></a>
**2. How do you tell whether a problem needs AI at all?**

<details class="qa-answer">
<summary>Show answer</summary>

Use traditional software when rules are clear, outputs must be exact and deterministic, and errors are costly (tax calculations, access control). Use AI when inputs are unstructured or varied (language, images), rules are too many or fuzzy to write, and some error is tolerable or reviewable. Also check: is there data to evaluate it, what does a mistake cost, can a simpler heuristic get 80% of the value, and does the ROI justify ongoing model costs? Often the answer is hybrid: AI for understanding, code for decisions and enforcement.

</details>

<a id="q-3"></a>
**3. How do you show that an AI feature is worth its cost?**

<details class="qa-answer">
<summary>Show answer</summary>

Define the business metric it should move (time saved per task, tickets deflected, conversion, revenue, error reduction) and measure against a baseline with an A/B test or before/after comparison. Subtract total costs: model and infrastructure, engineering and maintenance, human review, and the cost of errors. Include adoption rate: an accurate feature nobody uses has no ROI. Report payback period and per-unit economics (cost per resolved ticket vs human cost).

</details>

<a id="q-4"></a>
**4. Hallucinations show up in production. Walk me through your response.**

<details class="qa-answer">
<summary>Show answer</summary>

Triage severity (a wrong fact in a chatbot vs wrong medical or financial information). Contain if serious (disable the feature, add a guardrail, roll back). Reproduce from traces: was the right context retrieved, did the model ignore it, or was there no answer available? Fix at the root (retrieval, grounding instructions, abstention behavior, verification step), add the case to the regression set, and monitor hallucination metrics. Communicate transparently with affected users if needed.

</details>

<a id="q-5"></a>
**5. API model or self-hosted open model: how do you decide?**

<details class="qa-answer">
<summary>Show answer</summary>

Compare: quality on your eval set (is an open model good enough?), data sensitivity and residency requirements, volume and traffic shape (high steady volume favors self-hosting), latency needs, customization (fine-tuning, full control over versions), team capacity to run GPU infrastructure, and total cost of ownership. A common path: start with APIs for speed, then move high-volume or sensitive workloads to self-hosted models once requirements are clear.

</details>

<a id="q-6"></a>
**6. How do you keep stakeholder expectations realistic on AI projects?**

<details class="qa-answer">
<summary>Show answer</summary>

Set expectations early that AI is probabilistic: agree on what "good enough" means with measurable acceptance criteria and an eval set; show prototypes on real data quickly, including failure cases; communicate in terms of rates ("correct on 92% of test questions, abstains on 5%"); plan for human review where errors are costly; deliver iteratively with regular demos; and be explicit about risks, costs and timelines for improving quality.

</details>

<a id="q-7"></a>
**7. A RAG system performs poorly. How do you debug it?**

<details class="qa-answer">
<summary>Show answer</summary>

Build or use an eval set, then debug stage by stage on failing questions: (1) Is the answer in the corpus? (2) Was it parsed correctly? (3) Is it in a sensible chunk? (4) Was it retrieved, and at what rank? (5) Did it survive reranking and make it into the prompt? (6) Did the model use it correctly? Categorize failures, fix the biggest category first (often parsing or retrieval), and re-measure after each change. (see [9.8](../guide-09-rag.md#sec-9-8))

</details>

<a id="q-8"></a>
**8. How do you keep up with a field that changes this fast?**

<details class="qa-answer">
<summary>Show answer</summary>

Give concrete habits: follow key papers (arXiv, Hugging Face daily papers), lab and engineering blogs, a few trusted newsletters and practitioners; read technical reports of major model releases; try new models and tools hands-on on your own eval set; contribute to or read open-source code (vLLM, inference engines, agent frameworks); and filter hype by asking whether something improves your metrics.

</details>

<a id="q-9"></a>
**9. How do you balance experimentation with reliability?**

<details class="qa-answer">
<summary>Show answer</summary>

Separate exploration from production: prototype quickly in sandboxes, but promote to production only through eval gates, staged rollouts (shadow, canary, A/B), feature flags and rollback plans. Keep a stable, well-tested core path with fallbacks, and run experiments at the edges. Track both innovation metrics (quality gains) and reliability metrics (SLOs, incident rate).

</details>

<a id="q-10"></a>
**10. Tell me about a difficult AI project and what you learned.**

<details class="qa-answer">
<summary>Show answer</summary>

Structure: *Problem* (business context and why it was hard); *Approach* (options you considered and why you chose one: e.g. RAG vs fine-tuning, model choice, eval design); *Trade-offs* (quality vs latency vs cost, build vs buy, what you deliberately didn't do); *Outcome* (quantified results: accuracy, latency, cost, adoption) and *Lessons* (what you'd do differently). Prepare a version with a technical deep dive ready, since interviewers will drill into one component.

</details>

<a id="q-11"></a>
**11. Your model produces biased or harmful outputs in production. What do you do?**

<details class="qa-answer">
<summary>Show answer</summary>

Act fast to contain: disable or restrict the affected path, add a guardrail, or roll back. Assess scope through logs (how many users, which cases). Find the root cause (data, prompt, model update, retrieval content). Fix and validate with targeted tests and fairness metrics; involve legal, policy and comms where needed; communicate with affected users; run a blameless post-mortem; and add monitoring so it's caught earlier next time.

</details>

<a id="q-12"></a>
**12. An AI system is over budget. How do you bring costs down?**

<details class="qa-answer">
<summary>Show answer</summary>

Attribute costs by feature, call type and user segment to find the biggest contributors. Then apply levers in order of effort: prompt trimming and caching, output caps, removing redundant calls, model routing to cheaper models, response caching, batch APIs, and eventually fine-tuning a smaller model for high-volume tasks. Verify each change against the eval set, and set budgets and alerts so it doesn't creep back.

</details>

<a id="q-13"></a>
**13. Tell me about a time you traded accuracy for latency.**

<details class="qa-answer">
<summary>Show answer</summary>

Frame: the user experience requirement (e.g. autocomplete needs < 300 ms; a report can take a minute), the measured quality–latency curve of options, and the decision. Good answers show options beyond a binary choice: a fast model for the first response plus a slower model in the background, routing by difficulty, streaming to cut perceived latency, speculative decoding, or caching. Quantify the result.

</details>

<a id="q-14"></a>
**14. Quality is slowly getting worse in production. How do you handle it?**

<details class="qa-answer">
<summary>Show answer</summary>

Detect it with continuous evaluation and monitoring (sampled judge scores, user feedback, task success). Diagnose: input drift (new topics, languages, user types), stale knowledge base, a silent model version change by the provider, upstream data or parsing changes, or prompt changes. Fix accordingly (update index, re-tune prompts, pin versions, retrain), add the new cases to evals, and set alerts on leading indicators.

</details>

<a id="q-15"></a>
**15. How do you explain AI limitations to non-technical people?**

<details class="qa-answer">
<summary>Show answer</summary>

Use analogies and concrete examples: "It's like a very fast, well-read new employee who sometimes confidently misremembers." Show real failure examples alongside successes; express quality as rates on realistic tests; explain what mitigations exist (citations, human review) and what residual risk remains; and tie limitations to business impact and decisions they need to make.

</details>

<a id="q-16"></a>
**16. How would you build an AI feature with very little labeled data?**

<details class="qa-answer">
<summary>Show answer</summary>

Start with a strong foundation model and prompting (zero/few-shot), since it needs little data. Create a small, high-quality eval set with experts; use LLMs to generate synthetic examples and draft labels that humans review; use active learning to label the most informative cases; collect feedback from early users as labels; and only fine-tune once you have enough quality data and a clear gap.

</details>

<a id="q-17"></a>
**17. How have you worked with cross-functional partners on AI projects?**

<details class="qa-answer">
<summary>Show answer</summary>

Show how you worked with product (defining success metrics and scope), design (UX for uncertainty, feedback, human-in-the-loop), domain experts (eval sets, rubrics), legal and security (privacy, compliance), and infrastructure (deployment, cost). Give an example where you translated technical constraints into product decisions or resolved a disagreement with data.

</details>

<a id="q-18"></a>
**18. Where do you think AI engineering is heading in the next few years?**

<details class="qa-answer">
<summary>Show answer</summary>

Reasonable themes: more capable agents doing longer autonomous tasks, with harness design, evaluation and reliability engineering becoming central; standard protocols (MCP, A2A) for tools and agent interoperability; cheaper inference pushing AI into more products and on-device; evaluation and observability maturing into a discipline; more regulation and governance work; and engineers spending more time specifying, verifying and supervising AI work than writing every line. Show a balanced view with uncertainty, not hype.

</details>

<a id="q-19"></a>
**19. Why do you want this role?**

<details class="qa-answer">
<summary>Show answer</summary>

Connect three things: what excites you about the work (specific problems the team solves), what you bring (relevant experience, projects, domain expertise), and what you want to grow into. Reference the company's product, recent releases or engineering blog to show research. Avoid generic answers about AI being "the future."

</details>

<a id="q-20"></a>
**20. A PM wants to launch with a 15% hallucination rate on edge cases. How do you raise the risk?**

<details class="qa-answer">
<summary>Show answer</summary>

Quantify impact, not just the rate: how often edge cases occur in real traffic, what a hallucination costs in this context (user trust, legal, safety), and examples of actual failures. Offer options: mitigations (abstention, citations, guardrails, human review for those cases), narrowing scope to exclude edge cases, a limited beta with monitoring, or a delay with a plan to reduce the rate. Recommend one with clear criteria, and agree on monitoring and a rollback trigger. The goal is an informed decision, not a veto.

</details>

<a id="q-21"></a>
**21. An executive asks why the AI can't be 100% accurate. What do you say?**

<details class="qa-answer">
<summary>Show answer</summary>

Explain that LLMs generate the most likely answer based on patterns learned from data rather than looking up verified facts, so they can produce confident but wrong answers, especially on rare or ambiguous cases, and that language tasks often have no single correct answer. Compare to human experts, who also make errors. Then focus on what you control: how accuracy is measured, current rate, how you reduce errors (grounding in company data, verification, human review on high-stakes cases), and how residual risk is managed.

</details>

<a id="q-22"></a>
**22. A complex agent scores 15% higher on benchmarks than a simpler RAG pipeline that's easier to run. Which do you ship?**

<details class="qa-answer">
<summary>Show answer</summary>

Ask: does the 15% hold on *our* eval set and translate into user or business value? What are the costs: latency, per-request cost, failure modes, debugging and on-call burden, team expertise, and reliability variance (agents are less predictable)? Options: ship the simple RAG pipeline first and add agentic behavior only for the query types where it clearly wins (routing), or run an A/B test. Default to simplicity unless the gain is significant where it matters and the team can operate the complexity.

</details>

---

[← 20.13](practice-13-coding.md) · [Practice Hub](index.md) · [Guide Hub](../index.md) · [Guide Hub →](../index.md)
