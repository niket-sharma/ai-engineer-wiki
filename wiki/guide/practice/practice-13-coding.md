---
title: "Practice 20.13 — Hands-On Coding"
aliases: []
tags: [guide, practice, coding]
related: []
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Practice 20.13 — Hands-On Coding

> **🎯 32 practice questions** · Answer out loud before clicking **Show answer** · **Review theory:** [Part 16: Coding Drills](../guide-16-coding-drills.md)

These are short reference implementations to practice from memory. Several build on Part 16. Assume helper functions `llm(prompt) -> str`, `chat(messages, tools=None)`, and `embed(list_of_texts) -> np.ndarray` (normalized rows) where shown.

<a id="q-1"></a>
**1. Code a minimal RAG pipeline with embeddings and a vector store.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
import numpy as np
class RAG:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vecs = embed(chunks)                     # (N, d), L2-normalized
    def retrieve(self, q, k=4):
        s = self.vecs @ embed([q])[0]
        return [self.chunks[i] for i in np.argsort(-s)[:k]]
    def answer(self, q):
        ctx = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(self.retrieve(q)))
        return llm(f"Answer only from the context and cite [ids]. "
                   f"If the answer isn't there, say so.\n\n{ctx}\n\nQuestion: {q}")
```
In production, swap the in-memory matrix for a vector DB (pgvector, Qdrant) and add a reranker.

</details>

<a id="q-2"></a>
**2. Code a small agent with a calculator and a search tool.**

<details class="qa-answer">
<summary>Show answer</summary>

Use the agent loop in 16.13 with tools such as:
```python
import ast, operator as op
OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow}
def calculator(expr: str) -> float:              # safe eval, no exec
    def ev(n):
        if isinstance(n, ast.Constant): return n.value
        if isinstance(n, ast.BinOp): return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -ev(n.operand)
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr, mode="eval").body)
TOOLS = {"calculator": calculator, "web_search": lambda query: search_api(query)[:3]}
```

</details>

<a id="q-3"></a>
**3. Code semantic search with embeddings and cosine similarity.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
def semantic_search(query, docs, doc_vecs, k=5):
    q = embed([query])[0]
    sims = doc_vecs @ q / (np.linalg.norm(doc_vecs, axis=1) * np.linalg.norm(q))
    top = np.argsort(-sims)[:k]
    return [(docs[i], float(sims[i])) for i in top]
```

</details>

<a id="q-4"></a>
**4. Code three chunkers: fixed-size, recursive and semantic.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
def fixed(text, size=1000, overlap=150):
    return [text[i:i+size] for i in range(0, len(text), size - overlap)]

def recursive(text, size=1000, seps=("\n\n", "\n", ". ", " ")):
    if len(text) <= size: return [text]
    for sep in seps:
        if sep in text:
            out, cur = [], ""
            for part in text.split(sep):
                piece = part + sep
                if len(cur) + len(piece) > size and cur:
                    out.append(cur); cur = ""
                if len(piece) > size: out += recursive(piece, size, seps[1:])
                else: cur += piece
            return out + ([cur] if cur else [])
    return fixed(text, size, 0)

def semantic(sentences, threshold=0.75):
    v = embed(sentences); chunks, cur = [], [sentences[0]]
    for i in range(1, len(sentences)):
        if v[i] @ v[i-1] < threshold:            # topic shift
            chunks.append(" ".join(cur)); cur = []
        cur.append(sentences[i])
    return chunks + [" ".join(cur)]
```

</details>

<a id="q-5"></a>
**5. Code a prompt template class that checks its variables.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
import string
class PromptTemplate:
    def __init__(self, template: str):
        self.t = string.Template(template)
        self.vars = {m[1] or m[2] for m in string.Template.pattern.findall(template) if m[1] or m[2]}
    def render(self, **kw):
        missing = self.vars - kw.keys()
        if missing: raise KeyError(f"missing variables: {missing}")
        return self.t.substitute({k: str(v) for k, v in kw.items()})
p = PromptTemplate("Summarize for $audience:\n<doc>\n$doc\n</doc>")
```
Production versions add versioning, escaping of user content, and tests (or use Jinja2 with autoescape off and explicit delimiters).

</details>

<a id="q-6"></a>
**6. Code an LLM-as-judge evaluation loop.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
import json
JUDGE = """You are grading an answer against a reference.
Question: {q}\nReference: {ref}\nAnswer: {ans}
First explain briefly, then output JSON: {{"correct": true|false, "reason": "..."}}"""
def judge(q, ref, ans):
    out = llm(JUDGE.format(q=q, ref=ref, ans=ans))
    return json.loads(out[out.index("{"): out.rindex("}") + 1])
def evaluate(system, dataset):
    results = [judge(x["q"], x["ref"], system(x["q"])) for x in dataset]
    acc = sum(r["correct"] for r in results) / len(results)
    return acc, [r for r in results if not r["correct"]]   # failures for error analysis
```
Validate the judge against ~100 human labels before trusting it, and add a bootstrap CI.

</details>

<a id="q-7"></a>
**7. Code a streaming chat endpoint.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
app = FastAPI()
@app.post("/chat")
async def chat_endpoint(req: dict):
    async def gen():
        async for delta in model_stream(req["messages"]):     # provider SDK stream
            yield f"data: {json.dumps({'delta': delta})}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
```

</details>

<a id="q-8"></a>
**8. Code a tiny vector index from scratch.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
import heapq
class VectorIndex:
    def __init__(self, dim): self.ids, self.vecs = [], np.empty((0, dim), dtype=np.float32)
    def add(self, id_, v):
        v = np.asarray(v, np.float32); v /= np.linalg.norm(v)
        self.ids.append(id_); self.vecs = np.vstack([self.vecs, v])
    def search(self, q, k=5):
        q = np.asarray(q, np.float32); q /= np.linalg.norm(q)
        s = self.vecs @ q
        idx = np.argpartition(-s, min(k, len(s)) - 1)[:k]
        return sorted(((float(s[i]), self.ids[i]) for i in idx), reverse=True)
```
To scale, add IVF: k-means the vectors into clusters and search only the `nprobe` closest clusters.

</details>

<a id="q-9"></a>
**9. Code conversation memory with a sliding window and a running summary.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
class Memory:
    def __init__(self, max_turns=8, max_tokens=3000):
        self.summary, self.turns = "", []
        self.max_turns, self.max_tokens = max_turns, max_tokens
    def add(self, role, text):
        self.turns.append({"role": role, "content": text})
        while len(self.turns) > self.max_turns or count_tokens(self.turns) > self.max_tokens:
            old = self.turns.pop(0)                         # evict oldest into the summary
            self.summary = llm(f"Update this summary with the new message.\n"
                               f"Summary: {self.summary}\nMessage: {old}")
    def messages(self, system):
        sys = system + (f"\n\nConversation so far: {self.summary}" if self.summary else "")
        return [{"role": "system", "content": sys}] + self.turns
```
(Summarize in batches in production to save calls.)

</details>

<a id="q-10"></a>
**10. Code a grounding check that catches unsupported claims.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
def check_grounding(answer, context):
    claims = json.loads(llm(f"List the factual claims in this answer as a JSON array of strings:\n{answer}"))
    verdicts = []
    for c in claims:
        v = llm(f"Context:\n{context}\n\nIs this claim fully supported by the context? "
                f"Answer SUPPORTED or UNSUPPORTED.\nClaim: {c}")
        verdicts.append((c, "UNSUPPORTED" not in v))
    unsupported = [c for c, ok in verdicts if not ok]
    return len(unsupported) == 0, unsupported
def safe_answer(q, context, retries=1):
    for _ in range(retries + 1):
        ans = llm(f"Answer only from context.\n{context}\nQ: {q}")
        ok, bad = check_grounding(ans, context)
        if ok: return ans
        context += f"\n(Do not claim: {bad})"
    return "I couldn't find a well-supported answer in the provided documents."
```

</details>

<a id="q-11"></a>
**11. Code retries with exponential backoff and jitter.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
import random, time
RETRYABLE = {429, 500, 502, 503, 504}
def with_retry(fn, max_tries=6, base=0.5, cap=30):
    for attempt in range(max_tries):
        try:
            return fn()
        except APIError as e:
            if e.status not in RETRYABLE or attempt == max_tries - 1: raise
            delay = e.retry_after or min(cap, base * 2 ** attempt)
            time.sleep(random.uniform(0, delay))           # full jitter
```

</details>

<a id="q-12"></a>
**12. Code a tool registry that validates and dispatches function calls.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
import jsonschema
class ToolRegistry:
    def __init__(self): self.tools = {}
    def register(self, name, fn, schema, description):
        self.tools[name] = (fn, schema)
        return {"name": name, "description": description, "input_schema": schema}
    def handle(self, call):                     # call has .id, .name, .arguments (dict)
        if call.name not in self.tools:
            return {"tool_call_id": call.id, "content": f"ERROR: unknown tool {call.name}"}
        fn, schema = self.tools[call.name]
        try:
            jsonschema.validate(call.arguments, schema)
            result = fn(**call.arguments)
            return {"tool_call_id": call.id, "content": json.dumps(result)[:8000]}
        except Exception as e:
            return {"tool_call_id": call.id, "content": f"ERROR: {e}"}
```

</details>

<a id="q-13"></a>
**13. Code a reranking step for search results.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
from sentence_transformers import CrossEncoder
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
def rerank(query, docs, top_n=5):
    scores = reranker.predict([(query, d) for d in docs])
    return [d for _, d in sorted(zip(scores, docs), key=lambda x: -x[0])][:top_n]
```
Without a model, a lexical fallback scores term overlap (e.g. BM25) and combines it with the dense score.

</details>

<a id="q-14"></a>
**14. Code a PDF-to-chunks parser.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
import fitz  # PyMuPDF
def parse_pdf(path, size=1000, overlap=150):
    chunks = []
    for page_no, page in enumerate(fitz.open(path), start=1):
        text = page.get_text("text")
        for i, piece in enumerate(recursive(text, size)):     # from Q4
            chunks.append({"text": piece, "page": page_no, "source": path, "idx": i})
    return chunks
```
Add OCR for scanned pages and table extraction (pdfplumber, Docling) for real documents.

</details>

<a id="q-15"></a>
**15. Code cosine similarity, dot product and Euclidean distance without libraries.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
import math
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def norm(a): return math.sqrt(dot(a, a))
def cosine(a, b): return dot(a, b) / (norm(a) * norm(b))
def euclidean(a, b): return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
```

</details>

<a id="q-16"></a>
**16. Code token counting and context-budget trimming.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
def n_tokens(text): return len(enc.encode(text))
def fit_messages(system, history, docs, limit=128_000, reserve_output=4_000):
    budget = limit - reserve_output - n_tokens(system)
    kept_docs = []
    for d in docs:                                  # docs ranked by relevance
        if n_tokens(d) > budget * 0.6: continue
        kept_docs.append(d); budget -= n_tokens(d)
    kept_hist = []
    for m in reversed(history):                     # newest turns first
        t = n_tokens(m["content"])
        if t > budget: break
        kept_hist.insert(0, m); budget -= t
    return kept_docs, kept_hist
```
Use each provider's own tokenizer or token-counting endpoint for exact counts.

</details>

<a id="q-17"></a>
**17. Code a simple prompt version store.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
import hashlib, datetime
class PromptStore:
    def __init__(self): self.versions = {}           # name -> list of versions
    def publish(self, name, text, author, notes=""):
        v = {"version": len(self.versions.get(name, [])) + 1, "text": text,
             "hash": hashlib.sha256(text.encode()).hexdigest()[:12],
             "author": author, "notes": notes, "created": datetime.datetime.utcnow().isoformat()}
        self.versions.setdefault(name, []).append(v); return v["version"]
    def get(self, name, version=None):
        vs = self.versions[name]
        return vs[-1] if version is None else vs[version - 1]
```
Back it with git or a database, log the prompt hash with every request, and gate `publish` on eval results.

</details>

<a id="q-18"></a>
**18. Code a response cache for LLM calls.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
import hashlib, json, time
class LLMCache:
    def __init__(self, ttl=3600): self.store, self.ttl = {}, ttl
    def key(self, model, messages, params):
        return hashlib.sha256(json.dumps([model, messages, params], sort_keys=True).encode()).hexdigest()
    def get_or_call(self, model, messages, params, call):
        k = self.key(model, messages, params)
        hit = self.store.get(k)
        if hit and time.time() - hit[1] < self.ttl: return hit[0]
        out = call(model, messages, **params)
        if params.get("temperature", 1) == 0: self.store[k] = (out, time.time())  # cache deterministic calls
        return out
```

</details>

<a id="q-19"></a>
**19. Code a semantic cache.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
class SemanticCache:
    def __init__(self, threshold=0.92): self.vecs, self.answers, self.th = [], [], threshold
    def lookup(self, query):
        if not self.vecs: return None
        q = embed([query])[0]
        sims = np.array(self.vecs) @ q
        i = int(np.argmax(sims))
        return self.answers[i] if sims[i] >= self.th else None
    def store(self, query, answer):
        self.vecs.append(embed([query])[0]); self.answers.append(answer)
```
Scope the cache per tenant, tune the threshold on labeled near-duplicate pairs, and never cache personalized or time-sensitive answers.

</details>

<a id="q-20"></a>
**20. Code a basic prompt-injection detector.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
import re
PATTERNS = [r"ignore (all|any|the)? ?(previous|prior|above) (instructions|prompts)",
            r"you are now", r"system prompt", r"disregard .* rules", r"reveal .* (prompt|instructions)",
            r"<\|.*?\|>", r"act as (dan|developer mode)"]
def injection_score(text):
    rule_hits = sum(bool(re.search(p, text, re.I)) for p in PATTERNS)
    clf = injection_classifier(text)            # e.g. a fine-tuned DeBERTa/Prompt-Guard style model, 0..1
    return max(clf, min(1.0, rule_hits * 0.5))
def screen(text, threshold=0.8):
    return "block" if injection_score(text) >= threshold else "allow"
```
Detection is one layer only: the real defense is limiting what the model can do with injected instructions.

</details>

<a id="q-21"></a>
**21. Code an output guardrail for PII leaks and off-topic replies.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
PII = {"email": r"[\w.+-]+@[\w-]+\.[\w.]+", "phone": r"\+?\d[\d\s().-]{8,}\d",
       "ssn": r"\b\d{3}-\d{2}-\d{4}\b", "card": r"\b(?:\d[ -]?){13,16}\b"}
def guard_output(answer, allowed_topics_vec, topic_threshold=0.3):
    issues = [name for name, p in PII.items() if re.search(p, answer)]
    on_topic = float(embed([answer])[0] @ allowed_topics_vec) >= topic_threshold
    if not on_topic: issues.append("off_topic")
    if issues:
        redacted = answer
        for name, p in PII.items(): redacted = re.sub(p, f"[{name.upper()}]", redacted)
        return {"ok": False, "issues": issues, "text": redacted if on_topic else FALLBACK_MESSAGE}
    return {"ok": True, "issues": [], "text": answer}
```

</details>

<a id="q-22"></a>
**22. Code a researcher–writer–critic multi-agent loop.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
ROLES = {"researcher": "Find facts relevant to the task. Output bullet points with sources.",
         "writer": "Write a clear draft using only the research notes.",
         "critic": "List concrete problems with the draft, or reply APPROVED."}
def agent(role, content): return llm(f"{ROLES[role]}\n\n{content}")
def collaborate(task, max_rounds=3):
    notes = agent("researcher", task)
    draft = agent("writer", f"Task: {task}\nNotes:\n{notes}")
    for _ in range(max_rounds):
        review = agent("critic", f"Task: {task}\nDraft:\n{draft}")
        if "APPROVED" in review: break
        draft = agent("writer", f"Revise the draft.\nNotes:\n{notes}\nDraft:\n{draft}\nCritique:\n{review}")
    return draft
```

</details>

<a id="q-23"></a>
**23. Code causal scaled dot-product attention from scratch.**

<details class="qa-answer">
<summary>Show answer</summary>

See 16.2 (PyTorch). NumPy version:
```python
def attention_np(Q, K, V):                      # (T, d)
    T, d = Q.shape
    s = Q @ K.T / np.sqrt(d)
    s[np.triu(np.ones((T, T), bool), 1)] = -np.inf
    w = np.exp(s - s.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
    return w @ V
```

</details>

<a id="q-24"></a>
**24. Code multi-head attention, then convert it to grouped-query attention.**

<details class="qa-answer">
<summary>Show answer</summary>

Start from 16.3. GQA changes only the K/V projections and repeats K/V heads:
```python
class GQA(nn.Module):
    def __init__(self, d, n_heads, n_kv_heads):
        super().__init__()
        self.h, self.kv, self.hd = n_heads, n_kv_heads, d // n_heads
        self.q = nn.Linear(d, n_heads * self.hd, bias=False)
        self.k = nn.Linear(d, n_kv_heads * self.hd, bias=False)    # fewer KV heads
        self.v = nn.Linear(d, n_kv_heads * self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)
    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        v = self.v(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        rep = self.h // self.kv
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))
```
With `n_kv_heads == n_heads` it's MHA; with 1 it's MQA. The KV cache stores the un-repeated `k`, `v`.

</details>

<a id="q-25"></a>
**25. Code a KV cache with single-token decoding.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
class CachedMHA(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h, self.hd = h, d // h
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
    def forward(self, x, cache=None):              # x: (B, T_new, d)
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.h, self.hd).transpose(1, 2) for t in self.qkv(x).split(C, -1))
        if cache is not None:                       # append new K/V to the cache
            k = torch.cat([cache[0], k], dim=2); v = torch.cat([cache[1], v], dim=2)
        # prefill (T>1) needs a causal mask; a single new token may attend to everything cached
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(cache is None and T > 1))
        return self.o(y.transpose(1, 2).reshape(B, T, C)), (k, v)
# prefill: out, cache = attn(prompt_embeds)          decode: out, cache = attn(new_token_embed, cache)
```

</details>

<a id="q-26"></a>
**26. Code BPE encoding with learned merges.**

<details class="qa-answer">
<summary>Show answer</summary>

Training is in 16.8. Encoding applies merges in learned order:
```python
def bpe_encode(word, merges):
    ranks = {pair: i for i, pair in enumerate(merges)}
    symbols = list(word) + ["</w>"]
    while True:
        pairs = [(ranks.get((a, b), float("inf")), i) for i, (a, b) in enumerate(zip(symbols, symbols[1:]))]
        if not pairs: break
        rank, i = min(pairs)
        if rank == float("inf"): break
        symbols[i:i + 2] = [symbols[i] + symbols[i + 1]]
    return symbols
```

</details>

<a id="q-27"></a>
**27. Code temperature, top-k and top-p sampling.**

<details class="qa-answer">
<summary>Show answer</summary>

See 16.6.

</details>

<a id="q-28"></a>
**28. Code an LRU cache with O(1) operations and per-entry expiry.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
from collections import OrderedDict
import time
class LRUCacheTTL:
    def __init__(self, capacity):
        self.cap, self.d = capacity, OrderedDict()          # key -> (value, expires_at)
    def get(self, key):
        if key not in self.d: return None
        value, exp = self.d[key]
        if exp is not None and time.monotonic() > exp:
            del self.d[key]; return None
        self.d.move_to_end(key); return value
    def put(self, key, value, ttl=None):
        if key in self.d: self.d.move_to_end(key)
        self.d[key] = (value, time.monotonic() + ttl if ttl else None)
        if len(self.d) > self.cap: self.d.popitem(last=False)   # evict least recently used
```
`OrderedDict` gives O(1) moves and pops (a hash map plus doubly linked list underneath). Expired entries are removed lazily on access.

</details>

<a id="q-29"></a>
**29. Code a token-bucket limiter where cost depends on tokens, then make it work across servers.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
class TokenBucket:
    def __init__(self, capacity, refill_per_sec):
        self.cap, self.rate = capacity, refill_per_sec
        self.tokens, self.last = capacity, time.monotonic()
    def allow(self, cost):                       # cost = estimated input + max output tokens
        now = time.monotonic()
        self.tokens = min(self.cap, self.tokens + (now - self.last) * self.rate); self.last = now
        if self.tokens >= cost:
            self.tokens -= cost; return True
        return False
```
Distributed: keep `tokens` and `last` per key in Redis and update them atomically with a Lua script (read, refill, check, decrement in one step) so concurrent servers share one bucket; reconcile with actual token usage after the response (refund or charge the difference).

</details>

<a id="q-30"></a>
**30. Code an async job that runs an LLM over 50,000 documents with a concurrency limit, retries and isolated failures.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
import asyncio, random
async def process_all(docs, call, concurrency=32, max_tries=5):
    sem = asyncio.Semaphore(concurrency)
    results, errors = {}, {}
    async def one(doc_id, text):
        async with sem:
            for attempt in range(max_tries):
                try:
                    results[doc_id] = await call(text); return
                except RetryableError:
                    await asyncio.sleep(random.uniform(0, min(30, 0.5 * 2 ** attempt)))
                except Exception as e:              # non-retryable: isolate, don't crash the batch
                    errors[doc_id] = repr(e); return
            errors[doc_id] = "max retries exceeded"
    await asyncio.gather(*(one(i, t) for i, t in docs.items()))
    return results, errors
```
For 50k items, also checkpoint results to disk periodically, process in chunks rather than creating all tasks at once if memory matters, and consider the provider's batch API (cheaper, no rate-limit juggling).

</details>

<a id="q-31"></a>
**31. Code an SSE parser that copes with events split across network chunks.**

<details class="qa-answer">
<summary>Show answer</summary>

```python
class SSEParser:
    def __init__(self): self.buf = ""
    def feed(self, chunk: str):
        """Yield complete events; keep partial data buffered across chunks."""
        self.buf += chunk.replace("\r\n", "\n")
        while "\n\n" in self.buf:
            raw, self.buf = self.buf.split("\n\n", 1)
            event, data = "message", []
            for line in raw.split("\n"):
                if line.startswith(":"): continue                 # comment / keep-alive
                field, _, value = line.partition(":")
                value = value[1:] if value.startswith(" ") else value
                if field == "event": event = value
                elif field == "data": data.append(value)
            if data:
                payload = "\n".join(data)
                if payload == "[DONE]": return
                yield event, json.loads(payload)
```
Feed it decoded text (use an incremental UTF-8 decoder, since a chunk boundary can split a multi-byte character).

</details>

<a id="q-32"></a>
**32. Code a minimal agent loop with tool dispatch, error handling and a step limit.**

<details class="qa-answer">
<summary>Show answer</summary>

See 16.13; combine it with the `ToolRegistry` from Q12 above, and add a token/cost budget check each iteration.

</details>

---

[← 20.12](practice-12-design-rounds.md) · [Practice Hub](index.md) · [Guide Hub](../index.md) · [20.14 →](practice-14-judgment-behavioral.md)
