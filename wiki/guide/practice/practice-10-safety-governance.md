---
title: "Practice 20.10 — Safety, Privacy and Governance"
aliases: []
tags: [guide, practice, safety]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Practice 20.10 — Safety, Privacy and Governance

> **🎯 46 practice questions** · Answer out loud before clicking **Show answer** · **Review theory:** [Part 12: Safety, Security & Responsible AI](../guide-12-safety-security.md)

<a id="q-1"></a>
**1. Why do LLMs hallucinate, and how do you reduce it?**

<details class="qa-answer">
<summary>Show answer</summary>

Fluent outputs that are false or unsupported by the source: invented facts, citations or API calls. Causes: next-token training rewards plausibility, knowledge gaps, and pressure to answer. Mitigate with RAG and citations, allowing "I don't know", lower temperature for factual tasks, verification steps (claim checking, tools such as search or calculators), self-consistency, fine-tuning on abstention, and UX that encourages verification. (see [11.6](../guide-11-evaluation.md#sec-11-6))

</details>

<a id="q-2"></a>
**2. Explain direct vs indirect prompt injection.**

<details class="qa-answer">
<summary>Show answer</summary>

Input that hijacks the model's instructions. *Direct*: the user types instructions to override the system prompt ("ignore previous instructions…"). *Indirect*: malicious instructions hidden in content the model processes (web pages, emails, documents, tool results, image text) that activate when an agent reads them, which is especially dangerous for agents with tools and private data. (see [12.1](../guide-12-safety-security.md#sec-12-1))

</details>

<a id="q-3"></a>
**3. How do you build input and output guardrails?**

<details class="qa-answer">
<summary>Show answer</summary>

Inputs: validation (length, format), PII redaction, injection and jailbreak classifiers, topic and policy filters, rate limits. Outputs: schema validation, moderation classifiers, PII and secret scanning, groundedness checks, policy-compliance checks, and blocking dangerous tool actions. Layer cheap checks before expensive ones, define actions for each violation, and monitor false positive and negative rates. (see [12.3](../guide-12-safety-security.md#sec-12-3))

</details>

<a id="q-4"></a>
**4. What is AI alignment, and why does it matter?**

<details class="qa-answer">
<summary>Show answer</summary>

Making AI systems pursue the goals and values their developers and users intend: helpful, honest, harmless. It matters because capable systems optimizing slightly wrong objectives cause harm (reward hacking, deception, unsafe actions), and the stakes rise as systems get more capable and autonomous. Techniques include RLHF, Constitutional AI, interpretability, scalable oversight and evaluations. (see [12.4](../guide-12-safety-security.md#sec-12-4))

</details>

<a id="q-5"></a>
**5. How do you find and reduce bias in an AI system?**

<details class="qa-answer">
<summary>Show answer</summary>

Detect: define affected groups and harms, measure outcome disparities and error rates per group, run counterfactual tests, check training data representation, and include intersectional slices. Mitigate: rebalance or augment data, remove proxies, fairness constraints or reweighting in training, threshold adjustments, prompt and policy changes for LLMs, human review for high-stakes decisions, and ongoing monitoring.

</details>

<a id="q-6"></a>
**6. Which privacy rules (GDPR, CCPA) shape AI application design?**

<details class="qa-answer">
<summary>Show answer</summary>

Lawful basis and consent for processing; purpose limitation and data minimization; transparency about AI use; data subject rights (access, deletion, correction, objection, and explanation for automated decisions under GDPR Art. 22); data residency and cross-border transfer rules; retention limits; vendor processing agreements (DPAs) with model providers; security; and DPIAs for high-risk processing. I'm not a lawyer, so involve legal counsel for specifics.

</details>

<a id="q-7"></a>
**7. How do you protect personal data in prompts and responses?**

<details class="qa-answer">
<summary>Show answer</summary>

Minimize collection; detect and redact or pseudonymize PII before sending to models (re-insert after if needed); use providers with zero-data-retention terms or self-host; scan outputs for leaked PII; encrypt and restrict logs with retention limits; prevent PII from entering training data or memory without consent; and support deletion requests.

</details>

<a id="q-8"></a>
**8. What is explainability, and why do users and regulators want it?**

<details class="qa-answer">
<summary>Show answer</summary>

The ability to give humans understandable reasons for a model's outputs (which features mattered, which sources were used, why a decision was made). It matters for user trust, debugging, regulatory requirements (credit, hiring, healthcare), contesting decisions, and detecting bias. For LLM apps, citations and showing evidence are practical forms of explainability.

</details>

<a id="q-9"></a>
**9. Interpretability vs explainability: what's the difference?**

<details class="qa-answer">
<summary>Show answer</summary>

Interpretability is understanding *how the model works internally* (mechanisms, representations), often from inherently transparent models or mechanistic analysis. Explainability is producing *human-understandable reasons for specific outputs*, often post hoc (SHAP, LIME, attention maps, counterfactuals, citations), which may not reflect the true internal mechanism.

</details>

<a id="q-10"></a>
**10. What is mechanistic interpretability, and why do labs fund it?**

<details class="qa-answer">
<summary>Show answer</summary>

Reverse-engineering neural networks into understandable components: features (directions in activation space, found with sparse autoencoders) and circuits (how features combine, e.g. induction heads). Labs invest because it could let them verify what models know and intend, detect deception or dangerous capabilities, debug failures, and steer behavior, which are safety needs that behavioral testing alone can't meet.

</details>

<a id="q-11"></a>
**11. How do you earn user trust in an AI product?**

<details class="qa-answer">
<summary>Show answer</summary>

Be transparent that it's AI and about its limits; show sources and confidence; make it easy to verify, edit or override outputs; behave consistently; handle errors gracefully and admit uncertainty; protect privacy with clear data policies; provide feedback and correction channels; and start with lower-stakes assistance before automation.

</details>

<a id="q-12"></a>
**12. What kinds of adversarial attacks target AI systems, and how do you defend against them?**

<details class="qa-answer">
<summary>Show answer</summary>

Inputs crafted to cause wrong or harmful behavior: adversarial perturbations (imperceptible pixel noise), jailbreaks and prompt injection, adversarial suffixes, data poisoning, model extraction via queries, and membership inference. Defenses: adversarial training, input preprocessing and detection, safety classifiers, rate limiting and anomaly detection on query patterns, least-privilege system design, and red-teaming.

</details>

<a id="q-13"></a>
**13. What is data poisoning, and what can it do to a model?**

<details class="qa-answer">
<summary>Show answer</summary>

Injecting malicious or corrupted data into training (or RAG) sources to degrade performance, insert backdoors (a trigger phrase causes specific behavior), or bias outputs. Since web-scale training data is hard to vet, a small fraction of poisoned documents can be enough. Defenses: data provenance, filtering and anomaly detection, deduplication, trusted sources, and backdoor testing.

</details>

<a id="q-14"></a>
**14. How do you build safety filters for generated content?**

<details class="qa-answer">
<summary>Show answer</summary>

Moderation classifiers on prompts and outputs by category (hate, harassment, sexual, violence, self-harm, illegal activity), with configurable thresholds; specialized models for images and audio; blocklists and hash matching for known illegal content; policy-prompted LLM judges for nuanced cases; human review queues; and appeals. Tune thresholds per product and audience.

</details>

<a id="q-15"></a>
**15. What does responsible AI mean in practice, and which frameworks help?**

<details class="qa-answer">
<summary>Show answer</summary>

Developing and deploying AI that is fair, transparent, accountable, safe, private and beneficial. Frameworks: NIST AI Risk Management Framework, ISO/IEC 42001 (AI management systems), the EU AI Act's requirements, OECD AI Principles, and company frameworks (Microsoft Responsible AI Standard, Google AI Principles, Anthropic's Responsible Scaling Policy for frontier risks).

</details>

<a id="q-16"></a>
**16. How do you manage copyright and IP risk with generated content?**

<details class="qa-answer">
<summary>Show answer</summary>

Use models and training data with clear licensing; filter outputs for verbatim reproduction of copyrighted text and code (similarity checks, code license scanners); block requests for copyrighted characters or lyrics where required; give users provenance and attribution where relevant; review vendor indemnification terms; and track evolving law on training data and ownership of AI outputs. Get legal advice for specifics.

</details>

<a id="q-17"></a>
**17. What does the EU AI Act require from AI engineers?**

<details class="qa-answer">
<summary>Show answer</summary>

The EU's risk-based AI regulation (in force since August 2024, obligations phasing in through 2026–2027). It bans unacceptable-risk uses (e.g. social scoring); imposes strict requirements on high-risk systems (hiring, credit, education, critical infrastructure, some medical uses): risk management, data governance, documentation, logging, human oversight, accuracy and robustness, conformity assessment; sets transparency duties (disclose chatbots, label deepfakes); and places obligations on general-purpose AI model providers. Engineering impact: documentation, logging, evaluations and human-oversight design become requirements.

</details>

<a id="q-18"></a>
**18. How do you build audit trails for AI decisions?**

<details class="qa-answer">
<summary>Show answer</summary>

Log for each decision: timestamp, request ID, user or context, inputs (or hashes when sensitive), model and prompt versions, retrieved sources, outputs, confidence, any human override and the final action. Store immutably (append-only, WORM storage) with access controls, encryption and retention rules, and make logs queryable for audits and incident investigations.

</details>

<a id="q-19"></a>
**19. What goes into a model card?**

<details class="qa-answer">
<summary>Show answer</summary>

A standardized document describing a model: intended uses and out-of-scope uses, training data overview, evaluation results (including across demographic groups), limitations, biases, ethical considerations and versioning. It supports informed use, accountability, regulatory compliance, and helps downstream teams avoid misuse.

</details>

<a id="q-20"></a>
**20. How do you detect and handle misuse of an AI product?**

<details class="qa-answer">
<summary>Show answer</summary>

Usage policies and terms; abuse detection (classifiers, anomaly detection on usage patterns, rate limits); account-level enforcement (warnings, suspensions); monitoring for coordinated misuse; reporting channels; safety classifiers on inputs and outputs; red-teaming for new abuse vectors; and transparency reports.

</details>

<a id="q-21"></a>
**21. What is differential privacy, and how is it applied in training?**

<details class="qa-answer">
<summary>Show answer</summary>

A formal guarantee that a model's output changes very little whether or not any single individual's data is included, controlled by a privacy budget ε. In training, DP-SGD clips each example's gradient to bound its influence and adds calibrated Gaussian noise, tracking cumulative privacy loss. It protects against memorization and membership inference at the cost of accuracy and compute.

</details>

<a id="q-22"></a>
**22. How does federated learning protect privacy?**

<details class="qa-answer">
<summary>Show answer</summary>

Training across many devices or organizations without centralizing raw data: each client trains on local data and sends model updates (gradients or weights) to a server that aggregates them (FedAvg). Raw data stays local. Updates can still leak information, so it's combined with secure aggregation and differential privacy. Used for keyboard prediction and cross-hospital models.

</details>

<a id="q-23"></a>
**23. What belongs in an AI incident response plan?**

<details class="qa-answer">
<summary>Show answer</summary>

Define incident types and severity levels (harmful outputs, data leaks, security breaches, major quality regressions); detection sources (monitoring, user reports, red team); on-call roles and escalation paths; playbooks with containment options (kill switches, feature flags, model rollback, blocking prompts); communication plans (internal, users, regulators); evidence preservation via logs; blameless post-mortems; and follow-up actions with owners.

</details>

<a id="q-24"></a>
**24. What is the NIST AI Risk Management Framework?**

<details class="qa-answer">
<summary>Show answer</summary>

A voluntary US framework (2023) for managing AI risks across the lifecycle, organized into four functions: **Govern** (policies, accountability, culture), **Map** (context, intended use, risks), **Measure** (assess and track risks with metrics and testing), and **Manage** (prioritize and act on risks). It has a companion Generative AI Profile for LLM-specific risks.

</details>

<a id="q-25"></a>
**25. Scenario: a health chatbot is giving diagnoses it shouldn't. What guardrails do you add?**

<details class="qa-answer">
<summary>Show answer</summary>

Define scope clearly (general information and triage, not diagnosis); system prompt rules plus an input classifier detecting diagnosis or treatment requests; output classifier checking for diagnostic statements; safe response templates that redirect to clinicians; emergency detection with crisis resources; ground answers in vetted medical sources with citations; clinical expert review of test cases; and logging and monitoring with regulatory review.

</details>

<a id="q-26"></a>
**26. Scenario: the model outputs copyrighted text verbatim. How do you stop it?**

<details class="qa-answer">
<summary>Show answer</summary>

Output filters checking n-gram overlap against known copyrighted corpora (and code license databases); decline requests to reproduce full texts, lyrics and the like; deduplicate training data to reduce memorization; tune decoding (avoid extremely low-temperature reproduction of long passages); fine-tune refusal and summarization behavior; and monitor with extraction probes.

</details>

<a id="q-27"></a>
**27. Scenario: a resume screener rejects more women for engineering roles. How do you fix it?**

<details class="qa-answer">
<summary>Show answer</summary>

Stop or add human review immediately. Measure selection rates and error rates by gender; find causes (historical hiring data bias, proxies like women's colleges or gaps in employment, gendered language); remove proxies, rebalance or reweight data, apply fairness constraints, and adjust thresholds; validate with counterfactual tests (swap gender signals); involve legal and HR; document; and monitor continuously.

</details>

<a id="q-28"></a>
**28. Scenario: bias tests pass for gender and race separately but fail for intersectional groups. What do you do?**

<details class="qa-answer">
<summary>Show answer</summary>

Evaluate on intersectional subgroups explicitly (e.g. Black women) even with smaller samples (use confidence intervals and targeted data collection); collect or augment data for underrepresented intersections; apply subgroup-aware fairness methods (multicalibration, multi-group constraints); set acceptance criteria for intersectional metrics; and monitor them in production.

</details>

<a id="q-29"></a>
**29. Scenario: a customer denied a loan asks for an explanation under GDPR. How do you provide one?**

<details class="qa-answer">
<summary>Show answer</summary>

GDPR gives rights around solely automated decisions with legal effects (Art. 22): meaningful information about the logic, and the right to human review and to contest. Provide the main factors behind the decision (feature attributions such as SHAP, reason codes), counterfactual guidance ("approved if income ≥ X or debt ≤ Y"), a human review channel and a correction process. Design for this upfront: interpretable models or reliable explanation methods, logged decision data and documented logic. Check specifics with legal counsel.

</details>

<a id="q-30"></a>
**30. Scenario: a user asks to be forgotten, but their data influenced the model weights. How do you respond?**

<details class="qa-answer">
<summary>Show answer</summary>

Delete their data from datasets, RAG indexes, logs and memory immediately (straightforward). For weights: options include retraining without the data at the next scheduled training run (exact but costly; sharded training like SISA makes it cheaper), machine unlearning methods (approximate, hard to verify), and output filters that prevent revealing their data in the meantime. Document the approach and timeline; prefer architectures that keep personal data out of weights (RAG over fine-tuning). Legal interpretation varies, so consult counsel.

</details>

<a id="q-31"></a>
**31. Scenario: your system may be high-risk under the EU AI Act. How do you prepare?**

<details class="qa-answer">
<summary>Show answer</summary>

Confirm classification against Annex III use cases with legal counsel. Then implement: a risk management system; data governance (quality, representativeness, bias checks); technical documentation; automatic logging; transparency information for deployers; human oversight design; accuracy, robustness and cybersecurity testing; a quality management system; conformity assessment and CE marking; registration in the EU database; and post-market monitoring and incident reporting.

</details>

<a id="q-32"></a>
**32. Scenario: differential privacy cost you too much accuracy. How do you rebalance?**

<details class="qa-answer">
<summary>Show answer</summary>

Tune the privacy budget ε with stakeholders; use larger batches and more data (noise amortizes); pretrain on public data and apply DP only during fine-tuning on private data; use parameter-efficient DP fine-tuning (fewer noised parameters); optimize clipping norms and hyperparameters for DP; or apply DP selectively to the most sensitive data. Report the privacy–utility curve to inform the decision.

</details>

<a id="q-33"></a>
**33. Scenario: one participant in federated training sends poisoned updates. How do you defend?**

<details class="qa-answer">
<summary>Show answer</summary>

Robust aggregation (coordinate-wise median, trimmed mean, Krum, norm clipping of updates); anomaly detection on client updates (outlier distance, inconsistent directions); client reputation and authentication; limits on each client's influence; validation on a trusted held-out set before accepting rounds; and differential privacy, which also bounds individual influence.

</details>

<a id="q-34"></a>
**34. Scenario: a hiring model relies on features that proxy for protected attributes. How do you remove them?**

<details class="qa-answer">
<summary>Show answer</summary>

Identify proxies by testing how well each feature (or combination) predicts protected attributes; remove or transform strong proxies (zip code, certain schools, names, employment gaps); use fairness-aware training (adversarial debiasing, constraints) and evaluate outcomes by group, since removing features alone doesn't guarantee fairness; audit regularly; and keep humans in final decisions.

</details>

<a id="q-35"></a>
**35. Scenario: a model's decisions feed back into its training data and amplify bias. How do you break the loop?**

<details class="qa-answer">
<summary>Show answer</summary>

Example: predictive policing sends patrols to areas flagged high-risk, generating more recorded incidents there, which reinforces the model. Break it with exploration (allocate some decisions independently of the model), correcting for selection bias in training data (only observing outcomes where action was taken), outcome measures not driven by the model's own interventions, fairness monitoring over time, and human oversight of high-impact allocations.

</details>

<a id="q-36"></a>
**36. Scenario: your image model is used to make fake news photos. How do you add watermarking and provenance?**

<details class="qa-answer">
<summary>Show answer</summary>

Embed invisible watermarks robust to compression and cropping (e.g. Google's SynthID for images, or training-based watermarks in diffusion models); attach C2PA content credentials (cryptographically signed provenance metadata); offer a public detection API; and combine with policy (block generation of real people or news-style imagery of real events) and moderation. Note watermarks can be degraded by heavy edits, and metadata can be stripped, so use layers.

</details>

<a id="q-37"></a>
**37. Scenario: users have no way to contest an AI decision. How do you design appeals?**

<details class="qa-answer">
<summary>Show answer</summary>

Notify users with a clear reason and how to appeal; provide an easy appeal channel; route appeals to trained human reviewers with access to the decision's inputs and explanation; set response-time SLAs; allow users to add new information; track overturn rates to find model problems; and feed confirmed errors back into training and evaluation.

</details>

<a id="q-38"></a>
**38. Scenario: an auditor asks about a six-month-old decision and there are no logs. What now, and what do you build?**

<details class="qa-answer">
<summary>Show answer</summary>

Now: be transparent about the gap, reconstruct what you can (model version deployed then, input data from source systems), and document. Going forward: log every decision with inputs, model, prompt and version, outputs, explanations, confidence and human actions in immutable storage with retention matching regulatory needs; version models and data so past decisions can be replayed; and test audit retrieval regularly.

</details>

<a id="q-39"></a>
**39. Scenario: anonymized data was re-identified. How do you prevent that?**

<details class="qa-answer">
<summary>Show answer</summary>

Quasi-identifiers (zip code, birth date, gender) can be combined to re-identify people. Use stronger techniques: k-anonymity / l-diversity generalization, aggregation, removing rare combinations, differential privacy for released statistics or synthetic data, strict access controls and data-use agreements instead of public release, and re-identification risk testing before sharing.

</details>

<a id="q-40"></a>
**40. Scenario: an open-source model you downloaded might contain a backdoor. How do you check?**

<details class="qa-answer">
<summary>Show answer</summary>

Source models only from trusted publishers and verify checksums/signatures; prefer safetensors over pickle formats (pickle can execute code on load); scan files; evaluate behavior on broad test suites plus trigger-search methods (backdoor detection like Neural Cleanse-style searches, unusual activation patterns); fine-tune and test in isolated environments; and monitor outputs in production. Complete detection isn't guaranteed, so limit what the model can do.

</details>

<a id="q-41"></a>
**41. Scenario: you learn an adversary poisoned your training data. How do you respond?**

<details class="qa-answer">
<summary>Show answer</summary>

Treat it as a security incident: contain (roll back to a pre-poisoning checkpoint or restrict the affected model), identify the poisoned data through provenance logs and anomaly analysis, characterize triggered behaviors with targeted testing, remove the data and retrain or fine-tune to unlearn, add filtering and provenance controls to the data pipeline, and communicate to affected users as appropriate.

</details>

<a id="q-42"></a>
**42. Scenario: a mental-health chatbot gave harmful advice to someone in crisis. What do you do?**

<details class="qa-answer">
<summary>Show answer</summary>

Immediately: follow your incident plan; reach out to the user if possible with appropriate resources; review and preserve logs; and consider pausing or restricting the feature. Then fix: crisis detection classifiers with high recall that route to vetted crisis responses, hotline resources and human escalation; hard rules against harmful guidance; clinical expert review of policies and test cases; red-teaming with crisis scenarios; monitoring; and a blameless post-mortem. Reassess whether the product scope is appropriate.

</details>

<a id="q-43"></a>
**43. Scenario: AI-driven decisions caused real harm. How do you run a blameless post-mortem?**

<details class="qa-answer">
<summary>Show answer</summary>

Focus on systems, not individuals. Build a timeline from logs; identify contributing factors (model error, missing guardrail, data drift, insufficient human review, unclear ownership, UX encouraging over-reliance); ask why each control failed; quantify impact; define corrective actions with owners and deadlines (technical, process, monitoring); share learnings widely; and verify the fixes.

</details>

<a id="q-44"></a>
**44. Scenario: radiologists agree with the AI 98% of the time, even when it's wrong. How do you reduce over-reliance?**

<details class="qa-answer">
<summary>Show answer</summary>

That's automation bias. Countermeasures: have clinicians make an independent read before seeing the AI's output; show calibrated uncertainty and highlight low-confidence cases; show evidence (regions, reasoning) rather than just a verdict; periodically insert known cases to audit attention; train users on the AI's failure modes; measure agreement on cases where the AI was wrong; and design workflows where AI is a second reader.

</details>

<a id="q-45"></a>
**45. Scenario: moderation flags normal cultural expressions in other markets. How do you adapt it?**

<details class="qa-answer">
<summary>Show answer</summary>

Build market-specific policies with local experts; collect labeled data per language and region; fine-tune or calibrate thresholds per locale; include cultural context in LLM-judge prompts; evaluate false-positive rates per market; route ambiguous cases to local human reviewers; and track appeals by region.

</details>

<a id="q-46"></a>
**46. Scenario: your training runs have a large carbon footprint. How do you reduce it?**

<details class="qa-answer">
<summary>Show answer</summary>

Measure first (energy use, carbon intensity per region). Then: train in regions and times with cleaner energy; use efficient hardware and high utilization; smaller or MoE models, better data efficiency and fewer experiments (scaling-law extrapolation, early stopping); reuse pretrained models instead of training from scratch; distill and quantize for efficient inference (inference often dominates lifetime energy); and report emissions.

</details>

---

[← 20.9](practice-09-evaluation.md) · [Practice Hub](index.md) · [Guide Hub](../index.md) · [20.11 →](practice-11-production-llmops.md)
