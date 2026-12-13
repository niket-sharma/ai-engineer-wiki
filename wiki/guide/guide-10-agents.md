---
title: "Part 10 — LLM Agents & Tool Use"
aliases: []
tags: [guide, agents, tool-use, mcp]
related: ["[[agent-architectures]]", "[[agent-evaluation]]", "[[agent-memory]]", "[[function-calling]]", "[[langgraph-agents]]", "[[mcp-protocol]]", "[[multi-agent-systems]]", "[[tool-use]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 10 — LLM Agents & Tool Use

> **⏱ ~4 min read** · **Practice:** [Agents and Tool Use (54 Qs)](practice/practice-07-agents-tool-use.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-10-1"></a>
## 10.1 Definitions

- **Workflow**: LLM calls orchestrated along predefined code paths (chains, routers, parallel branches).
- **Agent**: the LLM dynamically decides the next step and which tools to call, in a loop, until a goal is met.
- **Rule**: use the simplest thing that works. Prefer workflows when the steps are known; use agents when the path is open-ended and errors are recoverable.

<a id="sec-10-2"></a>
## 10.2 The agent loop

```
while not done and steps < max_steps:
    response = llm(system + tools + history)
    if response.has_tool_calls:
        for call in response.tool_calls:
            result = execute(call)      # validated, sandboxed, with timeout
            history.append(result)
    else:
        done = True                     # final answer
```

**Function calling**: tools are described with a name, description, and JSON Schema for arguments. The model emits a structured call; your code executes it and returns the result as a tool message. The model never executes anything itself.

<!-- crosslink:start -->
**Deep dives:** [[agent-architectures]] · [[langgraph-agents]]
<!-- crosslink:end -->

<a id="sec-10-3"></a>
## 10.3 Common workflow and agent patterns

| Pattern | Description |
|---|---|
| Prompt chaining | Fixed sequence of LLM steps with checks between them |
| Routing | Classify input, dispatch to specialized prompt/model |
| Parallelization | Sectioning (independent subtasks) or voting (same task N times) |
| Orchestrator–workers | Lead LLM splits task dynamically, delegates to sub-agents, synthesizes |
| Evaluator–optimizer | Generator + critic loop until criteria are met |
| **ReAct** | Thought → Action → Observation loop |
| Plan-and-execute | Make a plan first, execute steps, re-plan on failure |
| Reflexion | Store verbal self-feedback from failures in memory, retry |

<!-- crosslink:start -->
**Deep dives:** [[agent-architectures]] · [[langgraph-agents]]
<!-- crosslink:end -->

<a id="sec-10-4"></a>
## 10.4 Tool design (agent–computer interface)

- Clear names and descriptions written for the model; include examples, edge cases, units.
- Few, well-scoped tools beat many overlapping ones.
- Return concise, high-signal results (paginate, truncate, summarize); return **actionable error messages**.
- Make tools **idempotent** where possible; require confirmation for destructive actions.
- Use absolute identifiers; avoid formats that are error-prone for models.

<!-- crosslink:start -->
**Deep dives:** [[function-calling]] · [[tool-use]]
<!-- crosslink:end -->

<a id="sec-10-5"></a>
## 10.5 Model Context Protocol (MCP)

- Open protocol (introduced by Anthropic, 2024) standardizing how LLM applications connect to tools and data.
- **Host** (the app) runs **clients**; each client connects to a **server** exposing:
  - **Tools** (model-invoked functions)
  - **Resources** (data the app can read into context)
  - **Prompts** (reusable templates)
- Transports: stdio (local) and streamable HTTP (remote), JSON-RPC messages, OAuth for remote auth.
- Value: write an integration once, use it in any MCP-compatible client (the "USB-C for AI apps" pitch).
- Security concerns: tool poisoning (malicious descriptions), over-broad permissions, prompt injection via tool results, supply-chain trust of servers.

<!-- crosslink:start -->
**Deep dives:** [[mcp-protocol]]
<!-- crosslink:end -->

<a id="sec-10-6"></a>
## 10.6 Memory

| Type | Implementation |
|---|---|
| Working / short-term | The context window (conversation + scratchpad) |
| Summarized | Rolling summaries / compaction of older turns |
| Long-term episodic | Vector store of past interactions, retrieved by similarity |
| Semantic / profile | Structured facts about user or domain (key-value, files, knowledge graph) |
| Procedural | Learned skills, saved prompts/playbooks |

Design questions: what to write, when, who can read it, how to forget/expire, how to prevent memory poisoning.

<!-- crosslink:start -->
**Deep dives:** [[agent-memory]]
<!-- crosslink:end -->

<a id="sec-10-7"></a>
## 10.7 Multi-agent systems

- **Why**: parallelism (breadth-first research), separation of concerns, context isolation (each sub-agent has a clean window), specialized prompts/tools.
- **Costs**: many more tokens, coordination failures, harder debugging, error propagation.
- **Topologies**: orchestrator–worker (most common), hierarchical, peer-to-peer/debate, blackboard.

<!-- crosslink:start -->
**Deep dives:** [[multi-agent-systems]]
<!-- crosslink:end -->

<a id="sec-10-8"></a>
## 10.8 Agent failure modes and mitigations

| Failure | Mitigation |
|---|---|
| Infinite loops / runaway cost | Max steps, token/cost budgets, loop detection |
| Wrong tool or bad arguments | Better descriptions, schema validation, few-shot examples, retry with error message |
| Hallucinated tool results | Only trust actual tool outputs; structured parsing |
| Compounding errors over long horizons | Checkpoints, verification steps, human-in-the-loop for key actions |
| Prompt injection via tool results | Treat tool output as data, least-privilege tools, confirmation for side effects |
| Context overflow | Compaction, sub-agents, external memory |
| Non-determinism | Low temperature for tool selection, eval suites with many trials |

<a id="sec-10-9"></a>
## 10.9 Evaluating agents

- **Outcome-based**: task success rate (did the final state meet the goal?), measured over many trials (report pass@k and pass^k for reliability).
- **Trajectory-based**: right tools, right order, number of steps, cost, latency, policy violations.
- **Benchmarks**: SWE-bench (Verified) for code agents, τ-bench (tool use with simulated users and policies), WebArena / OSWorld (web/computer use), GAIA (general assistant), Terminal-Bench.
- Build **sandboxed environments** with resettable state and automated graders.

<!-- crosslink:start -->
**Deep dives:** [[agent-evaluation]]
<!-- crosslink:end -->

---

[← Part 9](guide-09-rag.md) · [Guide Hub](index.md) · [Part 11 →](guide-11-evaluation.md)
