---
title: "Practice 20.7 — Agents and Tool Use"
aliases: []
tags: [guide, practice, agents, tool-use]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Practice 20.7 — Agents and Tool Use

> **🎯 54 practice questions** · Answer out loud before clicking **Show answer** · **Review theory:** [Part 10: LLM Agents & Tool Use](../guide-10-agents.md)

<a id="q-1"></a>
**1. What separates an agent from a single LLM call?**

<details class="qa-answer">
<summary>Show answer</summary>

An agent runs the LLM in a loop with tools: it decides the next action, calls a tool, observes the result, and continues until the goal is met. A simple LLM call is one input → one output with no actions, no state and no feedback. Agents handle open-ended multi-step tasks but cost more and fail in more ways. (see [Part 10](../guide-10-agents.md))

</details>

<a id="q-2"></a>
**2. How do agents remember things beyond one call?**

<details class="qa-answer">
<summary>Show answer</summary>

How an agent keeps information beyond one call: *working memory* (the context window: task, recent steps, tool results), *summarized memory* (compacted history), *long-term memory* (a store of facts, past episodes and preferences retrieved when relevant), and *procedural memory* (saved skills and playbooks). Design choices: what to write, when to read, how to expire it, and who can see it. (see [10.6](../guide-10-agents.md#sec-10-6))

</details>

<a id="q-3"></a>
**3. What is harness engineering?**

<details class="qa-answer">
<summary>Show answer</summary>

Building the code layer around a model that makes it work as a product: prompt and context assembly, tool definitions and execution, memory management, the agent loop and stop conditions, error handling and retries, input/output validation and guardrails, permissions and sandboxing, and evaluation and tracing. Same model, different harness → very different results.

</details>

<a id="q-4"></a>
**4. In a coding agent, which matters more: the model or the harness around it?**

<details class="qa-answer">
<summary>Show answer</summary>

Both, and they multiply. The model sets the ceiling on reasoning, code quality and tool use. The harness decides whether that capability is realized: good tools (file edit, search, shell, tests), context management (what files to read, compaction), permission and sandboxing, verification loops (run tests, read errors), and planning aids. Benchmarks show the same model swinging widely across scaffolds. A strong answer: model quality is necessary, the harness is what turns it into reliable task completion.

</details>

<a id="q-5"></a>
**5. Explain the ReAct loop for agents.**

<details class="qa-answer">
<summary>Show answer</summary>

A loop of Thought → Action → Observation: the model reasons about the next step, emits a tool call, receives the result, and reasons again, until it outputs a final answer. Simple, general and debuggable via the trace; weak spots are long horizons, loops and error compounding. (see [10.3](../guide-10-agents.md#sec-10-3))

</details>

<a id="q-6"></a>
**6. How does a plan-and-execute agent work, and why use one?**

<details class="qa-answer">
<summary>Show answer</summary>

A planner LLM writes a multi-step plan up front; an executor (often a cheaper model or a ReAct loop) carries out each step; the planner re-plans on failures or new information. Benefits: better long-horizon coherence, fewer expensive planner calls, and an inspectable plan for human approval.

</details>

<a id="q-7"></a>
**7. How does function calling let a model act on the world?**

<details class="qa-answer">
<summary>Show answer</summary>

The model is given tool definitions (name, description, JSON-Schema parameters) and can output a structured call instead of text. Application code executes it and returns the result as a message. This lets the model act on the world (search, query databases, call APIs, run code), which is the basis of agents. The model never executes anything itself.

</details>

<a id="q-8"></a>
**8. Structured output vs function calling: how do they differ?**

<details class="qa-answer">
<summary>Show answer</summary>

Structured output forces the model's *final response* to match a schema (e.g. extraction into JSON). Function calling lets the model *choose* whether and which tool to invoke, with arguments matching that tool's schema, then continue after the result. Under the hood both use schema-constrained generation; the difference is intent and control flow.

</details>

<a id="q-9"></a>
**9. What makes a tool definition good for an agent?**

<details class="qa-answer">
<summary>Show answer</summary>

Few, well-scoped tools with distinct purposes; clear names; descriptions written for the model (what it does, when to use it, examples, units, limits); strict parameter schemas with enums and required fields; concise, high-signal results (pagination, truncation); actionable error messages; idempotency where possible; and confirmation or permission gates for destructive actions. Test tool selection with evals. (see [10.4](../guide-10-agents.md#sec-10-4))

</details>

<a id="q-10"></a>
**10. How does an agent decide whether to use a tool or answer directly?**

<details class="qa-answer">
<summary>Show answer</summary>

The model chooses based on training and the prompt: tool descriptions, instructions ("always look up order status; never guess"), and its uncertainty. You shape it with explicit policies in the system prompt, `tool_choice` settings (auto, required, specific tool), few-shot examples, and evals that catch both unnecessary calls and missed calls.

</details>

<a id="q-11"></a>
**11. Single agent vs multi-agent: what's the difference?**

<details class="qa-answer">
<summary>Show answer</summary>

A single agent uses one loop and context with all tools. Multi-agent systems split work across agents with separate prompts, tools and context windows (orchestrator–workers, pipelines, debate). Multi-agent adds parallelism and context isolation but costs more tokens and adds coordination failures.

</details>

<a id="q-12"></a>
**12. When does a multi-agent design hurt more than it helps?**

<details class="qa-answer">
<summary>Show answer</summary>

They break down when subtasks are tightly coupled and need shared context (agents make conflicting assumptions), when handoffs lose information, when errors propagate between agents, and when token costs multiply. A single agent is better for sequential, interdependent work like most coding tasks. Multi-agent shines for parallelizable breadth work (research across many sources) and when context isolation helps.

</details>

<a id="q-13"></a>
**13. What is the Model Context Protocol, and what does it standardize?**

<details class="qa-answer">
<summary>Show answer</summary>

Model Context Protocol: an open protocol (introduced by Anthropic in 2024) for connecting AI applications to tools and data. A host app runs MCP clients that connect to MCP servers exposing **tools**, **resources** and **prompts** over JSON-RPC (stdio locally, streamable HTTP remotely, OAuth for auth). Build an integration once, use it in any MCP-compatible client. (see [10.5](../guide-10-agents.md#sec-10-5))

</details>

<a id="q-14"></a>
**14. How does MCP relate to plain function calling?**

<details class="qa-answer">
<summary>Show answer</summary>

Function calling is a model-API feature: you define tool schemas in each request and execute calls in your own code. MCP is a protocol layer above it: tools live in reusable, separately deployed servers with discovery, standard transport and auth, plus resources and prompts. The host still uses function calling under the hood to let the model invoke MCP tools.

</details>

<a id="q-15"></a>
**15. What are subagents, and why spawn them?**

<details class="qa-answer">
<summary>Show answer</summary>

Child agents spawned by a main agent to handle a focused subtask with their own fresh context window, instructions and tool set, returning a condensed result. Benefits: context isolation (the main context stays clean), parallelism and specialization. Costs: extra tokens and the risk of lost context in the handoff.

</details>

<a id="q-16"></a>
**16. Describe the kinds of memory an agent can have.**

<details class="qa-answer">
<summary>Show answer</summary>

*Short-term/working*: the current context window. *Long-term semantic*: durable facts (user preferences, domain knowledge) in a database or files. *Episodic*: records of past interactions and outcomes, retrieved by similarity to inform new tasks. *Procedural*: learned skills, playbooks and tools.

</details>

<a id="q-17"></a>
**17. How should an agent recover from tool failures and errors?**

<details class="qa-answer">
<summary>Show answer</summary>

Return tool errors to the model as informative messages so it can retry differently; retries with backoff for transient failures; schema validation of tool arguments; checkpoints so long tasks resume instead of restarting; fallbacks (alternate tools or models); step and cost budgets; escalation to a human when stuck; and logging full traces for debugging.

</details>

<a id="q-18"></a>
**18. What is the agent loop, and what stops it?**

<details class="qa-answer">
<summary>Show answer</summary>

The cycle: call the model → if it requested tools, run them and append results → repeat. It stops when the model returns a final answer without tool calls, a completion tool is called, a verifier confirms the goal, or a guard trips (max steps, cost or time budget, loop detection, error threshold).

</details>

<a id="q-19"></a>
**19. What is context engineering?**

<details class="qa-answer">
<summary>Show answer</summary>

Deciding what goes into the model's context window at each step: system instructions, tool definitions, retrieved knowledge, memory, conversation history and tool results. Good practice: keep only high-signal tokens, put stable content first (for caching), compact or offload old content, retrieve just-in-time, and isolate subtasks in subagents. Context quality often matters more than prompt wording. (see [8.2](../guide-08-prompt-context-engineering.md#sec-8-2))

</details>

<a id="q-20"></a>
**20. How does context compaction keep long agent runs going?**

<details class="qa-answer">
<summary>Show answer</summary>

When the context nears its limit, the harness replaces older content with a summary that keeps decisions, open tasks, key facts and file paths, and drops raw tool outputs and resolved detail. Variants: clearing old tool results, rolling summaries, or writing notes to external files the agent can re-read. Risk: losing details the agent later needs, so summaries must be structured and tested.

</details>

<a id="q-21"></a>
**21. What is loop engineering?**

<details class="qa-answer">
<summary>Show answer</summary>

Designing the agent's repeat cycle so it keeps making progress and stops at the right time: step budgets, a machine-checkable definition of done, what state carries between turns, verification before exit (code checks the agent's "done" claim), and specific feedback on failure. It targets failure modes like endless loops, repetition, forgetting, drift, false success and runaway cost.

</details>

<a id="q-22"></a>
**22. What is graph engineering for AI systems?**

<details class="qa-answer">
<summary>Show answer</summary>

Building an AI system as an explicit graph: nodes are small single-purpose functions (call a model, tool, DB or plain code) that read and update shared state; edges, including conditional ones decided by code, determine what runs next. Adds safe cycles with hard limits, checkpointing for resume, and human-approval pauses. LangGraph is the common framework for it.

</details>

<a id="q-23"></a>
**23. How do agents talk to tools and to each other?**

<details class="qa-answer">
<summary>Show answer</summary>

Patterns: direct messaging, centralized orchestration (all messages through a coordinator), publish–subscribe broadcast, and shared memory (blackboard). Protocols: MCP for agent-to-tool/data connections, A2A (Agent2Agent) for agent-to-agent communication across vendors (both now under the Linux Foundation), plus plain HTTP/REST and message queues (Kafka, RabbitMQ) for async work.

</details>

<a id="q-24"></a>
**24. What are agent skills, and how do they save context?**

<details class="qa-answer">
<summary>Show answer</summary>

Packaged, reusable capabilities for agents (introduced by Anthropic): a folder with a `SKILL.md` (name, description, instructions) plus optional scripts and resources. Only the short description is loaded into context by default; the full instructions and files load on demand when the task matches (progressive disclosure). This lets an agent carry many specialized procedures without bloating context.

</details>

<a id="q-25"></a>
**25. How do you test and evaluate agents?**

<details class="qa-answer">
<summary>Show answer</summary>

Sandboxed, resettable environments with realistic tasks; outcome graders (final state correct, tests pass); trajectory checks (right tools, policy compliance, step count, cost); many trials per task to measure reliability (pass@k and pass^k); simulated users for conversational agents; regression suites in CI; and human review of sampled traces. (see [10.9](../guide-10-agents.md#sec-10-9))

</details>

<a id="q-26"></a>
**26. What security risks come with agents, and how do you reduce them?**

<details class="qa-answer">
<summary>Show answer</summary>

Prompt injection (direct and indirect), data exfiltration, excessive permissions, destructive actions, tool poisoning or malicious MCP servers, credential leakage, runaway cost, and unsafe code execution. Mitigate with least-privilege scoped credentials, sandboxes, allow-lists, human approval for irreversible or high-impact actions, isolating untrusted content, output and egress filtering, rate and budget limits, and audit logs.

</details>

<a id="q-27"></a>
**27. An agent reads untrusted web or email content and can call tools. How do you stop injection and data exfiltration?**

<details class="qa-answer">
<summary>Show answer</summary>

Assume injected instructions will sometimes succeed and limit what they can do. Treat fetched content as data (delimit, label, never follow embedded instructions); separate privileged and quarantined contexts (a quarantined model reads untrusted text and returns only structured data); restrict egress (no arbitrary URLs, no sending data to recipients from untrusted content); require confirmation for sends, payments and deletes; keep secrets out of the context; and break the "lethal trifecta" of private data + untrusted content + external communication in a single agent.

</details>

<a id="q-28"></a>
**28. Reactive vs proactive agents: what's the difference?**

<details class="qa-answer">
<summary>Show answer</summary>

Reactive agents act only when prompted by a user or event. Proactive agents run on schedules or monitor triggers and take initiative (e.g. watching an inbox and drafting replies, alerting on anomalies). Proactive agents need stronger guardrails, permissioning and notification design, since no human starts each action.

</details>

<a id="q-29"></a>
**29. How do you keep token costs under control in long agent runs?**

<details class="qa-answer">
<summary>Show answer</summary>

Per-task token and cost budgets; context compaction and clearing old tool outputs; concise tool results; prompt caching for stable prefixes; cheaper models for routine steps and subagents; avoiding redundant tool calls; caching tool results; early termination when stuck; and tracking cost per task in observability.

</details>

<a id="q-30"></a>
**30. When should a human be in the loop, and how do you implement it?**

<details class="qa-answer">
<summary>Show answer</summary>

Pausing the agent for human approval, input or review at defined points. Needed for irreversible or high-impact actions (payments, deletions, sending external communications, production changes), low-confidence decisions, regulated domains, and early deployment while trust is being built. Implement with interrupt/resume and durable state.

</details>

<a id="q-31"></a>
**31. How do you stop an agent from taking harmful actions?**

<details class="qa-answer">
<summary>Show answer</summary>

Enforce policy in the tool layer, not just the prompt: allow-lists, parameter validation, rate limits, spending caps, dry-run modes, scoped credentials, approval gates for dangerous operations, sandboxed execution, and input/output classifiers. Log every action for audit.

</details>

<a id="q-32"></a>
**32. How does self-reflection improve an agent?**

<details class="qa-answer">
<summary>Show answer</summary>

The agent critiques its own output or trajectory (did the tests pass? does this answer the question?) and revises, either within a task (self-refine) or across attempts (Reflexion stores lessons from failures in memory). Most effective when grounded in external feedback such as test results or tool errors; pure self-critique can be overconfident.

</details>

<a id="q-33"></a>
**33. Code-writing agents vs tool-calling agents: what are the trade-offs?**

<details class="qa-answer">
<summary>Show answer</summary>

Tool-calling agents emit one structured call per step from a fixed menu. Code-generating agents (e.g. CodeAct, smolagents) write programs that call tools, use loops and variables, and combine several actions in one step. Code is more expressive and token-efficient for complex logic, but needs a secure sandbox and is harder to constrain.

</details>

<a id="q-34"></a>
**34. How do agents handle images, audio and other non-text media?**

<details class="qa-answer">
<summary>Show answer</summary>

Use multimodal models for perception (screenshots, documents, images); convert media to the form each step needs (captions, OCR, transcripts); store large media by reference rather than in context; add tools that produce media (image generation, TTS, charts); and manage the large token cost of images with resizing and selective inclusion.

</details>

<a id="q-35"></a>
**35. How do you manage state in complex agent workflows?**

<details class="qa-answer">
<summary>Show answer</summary>

Explicit typed state objects (task, plan, intermediate results, flags) rather than only chat history; a durable store (database or checkpointer) so runs survive crashes and can pause for humans; idempotent steps; versioned state schemas; and keeping only what's needed in the prompt while the rest stays in external state.

</details>

<a id="q-36"></a>
**36. How would you build a support agent that knows when to escalate to a human?**

<details class="qa-answer">
<summary>Show answer</summary>

Route by intent: FAQs → RAG workflow; account actions → agent with scoped tools; policy is enforced in tool code. Escalate to a human on explicit request, low confidence, repeated failure, policy edge cases, high-value or sensitive actions, or negative sentiment, passing a summary and context so the customer doesn't repeat themselves. Measure resolution rate, escalation precision, policy violations and CSAT. (see [15.4](../guide-15-system-design.md#sec-15-4))

</details>

<a id="q-37"></a>
**37. What is agent orchestration, and what tools implement it?**

<details class="qa-answer">
<summary>Show answer</summary>

Coordinating several LLM calls, tools and agents into a workflow: sequencing, routing, parallel fan-out and fan-in, state passing, error handling and human approvals. Implement with plain code for simple flows, or graph frameworks (LangGraph), durable workflow engines (Temporal) or agent SDKs for complex, long-running ones.

</details>

<a id="q-38"></a>
**38. What is Sakana Fugu, and how does it coordinate several models?**

<details class="qa-answer">
<summary>Show answer</summary>

Per the Outcome School summary of Sakana's report: Fugu is a family of "orchestrator" models that don't answer on their own but route work to a pool of frontier models. The fast variant scores worker models from the question's hidden state with a small selection head and sends the question to the best one. Fugu-Ultra writes a workflow per question (subtasks, which model handles each, what earlier results each can see, which model aggregates), supporting chains, best-of-N and tree-style collaboration; it's trained with SFT, evolutionary strategies and RL (GRPO). Verify benchmark claims in the original report.

</details>

<a id="q-39"></a>
**39. How do you let an agent run code safely?**

<details class="qa-answer">
<summary>Show answer</summary>

Run code in isolated containers or microVMs (gVisor, Firecracker, E2B-style sandboxes) with no host access; restrict network egress (allow-list or none); CPU, memory, time and disk limits; read-only mounts and scoped credentials; fresh environments per session; output size limits; and logging. Never execute model-written code in the application process.

</details>

<a id="q-40"></a>
**40. Scenario: an agent repeats the same steps forever. How do you detect and break the loop?**

<details class="qa-answer">
<summary>Show answer</summary>

Detect repeated identical tool calls or states (hash recent actions), lack of progress over N steps, and step/time/cost limits. Break by injecting a message telling the model it's repeating and to change approach, forcing a re-plan, switching strategy or model, or escalating to a human. Fix root causes: unclear stop criteria, unhelpful tool errors, or missing tools.

</details>

<a id="q-41"></a>
**41. Scenario: two tools give the agent contradictory answers. How should it decide?**

<details class="qa-answer">
<summary>Show answer</summary>

Give sources priority and freshness metadata (system of record beats cache); instruct the agent to surface conflicts rather than pick silently; query an authoritative tool to break the tie; have it reason about which is more reliable and cite both; and escalate to a human when the decision matters.

</details>

<a id="q-42"></a>
**42. Scenario: each task burns far too many tokens. How do you cut usage?**

<details class="qa-answer">
<summary>Show answer</summary>

Read traces to see where tokens go. Then: trim tool outputs (filters, pagination, summaries); clear or compact old context; reduce the number and verbosity of tool definitions or load them on demand; prompt caching; smaller models for subtasks; better tools so fewer steps are needed; and caching repeated tool calls.

</details>

<a id="q-43"></a>
**43. Scenario: tasks keep blowing past their cost budget. How do you enforce limits?**

<details class="qa-answer">
<summary>Show answer</summary>

Hard limits in the harness: track tokens, cost, tool calls and wall time per task, and stop or downgrade when thresholds are hit. Tell the agent its remaining budget so it can plan; warn at 80%; switch to cheaper models when nearing the cap; require approval to extend; and alert on outliers.

</details>

<a id="q-44"></a>
**44. Scenario: the agent assumes tools can do things they can't. How do you fix it?**

<details class="qa-answer">
<summary>Show answer</summary>

Improve tool descriptions (what it can't do, examples), tighten schemas with enums and formats, validate arguments and return clear errors, reduce overlapping tools, add few-shot examples of correct usage, and evaluate tool-call accuracy on a test set.

</details>

<a id="q-45"></a>
**45. Scenario: an agent wiped a production database. How do you make sure it never happens again?**

<details class="qa-answer">
<summary>Show answer</summary>

Least privilege: agents get read-only or scoped credentials; no production write access by default. Destructive operations require human approval; use dry-runs, soft deletes and staging environments; deny-list dangerous commands; keep backups and point-in-time recovery; and log everything. Then run a blameless post-mortem on how the permissions allowed it.

</details>

<a id="q-46"></a>
**46. Scenario: with dozens of tools, the agent often picks the wrong one. What do you do?**

<details class="qa-answer">
<summary>Show answer</summary>

Consolidate overlapping tools; rename and rewrite descriptions to make boundaries obvious; retrieve a relevant subset of tools per query (tool search) instead of listing all; route by intent to specialized subagents with smaller toolsets; add examples; and measure selection accuracy with evals.

</details>

<a id="q-47"></a>
**47. Scenario: tasks take too long to finish. How do you speed the agent up?**

<details class="qa-answer">
<summary>Show answer</summary>

Profile the trace. Run independent tool calls in parallel; use faster models for simple steps; cut unnecessary reasoning or verification loops; cache tool results; improve tools so tasks need fewer steps; precompute or prefetch context; stream progress to the user; and use subagents for parallel exploration.

</details>

<a id="q-48"></a>
**48. Scenario: after hours of work, an agent confidently drifts off-task. How do you diagnose and fix it?**

<details class="qa-answer">
<summary>Show answer</summary>

Inspect traces around compaction points and goal restatements; drift often follows lossy summaries or accumulated noise. Fix by keeping the goal and acceptance criteria pinned in a persistent task file or the system prompt; structured progress notes; periodic checkpoints that compare work against the goal (verifier or human); re-planning at milestones; and splitting work into bounded subtasks with clear done criteria.

</details>

<a id="q-49"></a>
**49. Scenario: the right tool is chosen but with the wrong arguments. How do you fix parameter extraction?**

<details class="qa-answer">
<summary>Show answer</summary>

Clarify parameter descriptions with formats and examples; use enums and strict typing; normalize inputs in code (dates, IDs); add a validation step that echoes back errors; resolve ambiguous references with a lookup tool first; ask the user when values are missing instead of guessing; and include tricky cases in the eval set.

</details>

<a id="q-50"></a>
**50. How do computer-use agents operate a desktop?**

<details class="qa-answer">
<summary>Show answer</summary>

A loop: take a screenshot → the vision-capable model decides an action (click coordinates, type text, key press, scroll) → the harness executes it on a real or virtual desktop → new screenshot → repeat. Challenges: precise grounding of clicks, latency per step, long horizons, and safety (they can act on anything visible). Run in VMs with limited permissions and confirmations for sensitive steps.

</details>

<a id="q-51"></a>
**51. How do browser agents navigate websites?**

<details class="qa-answer">
<summary>Show answer</summary>

Like computer use but scoped to a browser, usually via automation (Playwright, Chrome DevTools Protocol). The agent observes the page through the DOM or accessibility tree (often more reliable than pixels) plus screenshots, chooses actions (navigate, click element, fill form), and loops. Risks: prompt injection from web pages, sign-ins and payments, CAPTCHAs, and brittle sites.

</details>

<a id="q-52"></a>
**52. What does LangChain provide?**

<details class="qa-answer">
<summary>Show answer</summary>

A framework of composable abstractions for LLM apps: chat model wrappers across providers, prompt templates, output parsers, document loaders, text splitters, embeddings and vector store integrations, retrievers, tools, and agents. Components compose into chains (LCEL pipelines). Useful for fast prototyping and integrations; critics cite abstraction overhead, so many production teams use it selectively.

</details>

<a id="q-53"></a>
**53. What does LangGraph add for agent workflows?**

<details class="qa-answer">
<summary>Show answer</summary>

A library for building stateful agent workflows as graphs: you define a typed state, nodes (functions that read and update state), and edges (including conditional routing and cycles). It provides checkpointing (persistence and resume), interrupts for human-in-the-loop, streaming and multi-agent patterns. It gives explicit control over the loop, unlike opaque agent executors.

</details>

<a id="q-54"></a>
**54. What is the Open Knowledge Format (OKF)?**

<details class="qa-answer">
<summary>Show answer</summary>

An open standard published by Google Cloud's Data Cloud team (v0.1, June 2026) for recording what an organization knows about its data and systems as a folder of plain Markdown files with YAML frontmatter (the only required field is `type`). It records the *meaning* of data (definitions, caveats, relationships), not the data itself, so any agent or tool can read one common format instead of guessing what tables and fields mean.

</details>

---

[← 20.6](practice-06-embeddings-vector-search.md) · [Practice Hub](index.md) · [Guide Hub](../index.md) · [20.8 →](practice-08-multimodal-voice.md)
