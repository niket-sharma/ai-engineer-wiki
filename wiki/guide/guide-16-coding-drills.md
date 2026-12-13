---
title: "Part 16 — Coding Drills (implement from memory)"
aliases: []
tags: [guide, coding, algorithms]
related: ["[[dynamic-programming]]", "[[graph-algorithms]]", "[[heap-patterns]]", "[[pytorch-internals]]", "[[two-pointers-sliding-window]]"]
sources: ["raw/guide/ai-engineering-interview-revision-guide.md"]
relevance: high
last_updated: 2026-12-13
status: current
---

# Part 16 — Coding Drills (implement from memory)

> **⏱ ~5 min read** · **Practice:** [Hands-On Coding (32 Qs)](practice/practice-13-coding.md) · [Guide Hub](index.md) · [Cheat Sheet](guide-17-cheat-sheet.md)

<a id="sec-16-1"></a>
## 16.1 Numerically stable softmax and cross-entropy

<details class="qa-answer">
<summary>Show reference implementation</summary>

```python
import numpy as np

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)   # stability: subtract max
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def cross_entropy(logits, targets):
    # logits: (N, C), targets: (N,) int
    z = logits - logits.max(axis=1, keepdims=True)
    log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))  # log-softmax
    return -log_probs[np.arange(len(targets)), targets].mean()
```

</details>

<a id="sec-16-2"></a>
## 16.2 Scaled dot-product attention with causal mask (PyTorch)

<details class="qa-answer">
<summary>Show reference implementation</summary>

```python
import math, torch, torch.nn.functional as F

def attention(q, k, v, causal=True):
    # q, k, v: (B, H, T, D)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))   # (B,H,T,T)
    if causal:
        T = q.size(-2)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), 1)
        scores = scores.masked_fill(mask, float("-inf"))
    return F.softmax(scores, dim=-1) @ v
```

</details>

<!-- crosslink:start -->
**Deep dives:** [[pytorch-internals]]
<!-- crosslink:end -->

<a id="sec-16-3"></a>
## 16.3 Multi-head self-attention module

<details class="qa-answer">
<summary>Show reference implementation</summary>

```python
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.d = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        # (B, T, C) -> (B, H, T, D)
        q, k, v = (t.view(B, T, self.h, self.d).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # fused/Flash
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(y)
```

</details>

<!-- crosslink:start -->
**Deep dives:** [[pytorch-internals]]
<!-- crosslink:end -->

<a id="sec-16-4"></a>
## 16.4 Pre-norm transformer block with RMSNorm and SwiGLU

<details class="qa-answer">
<summary>Show reference implementation</summary>

```python
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.w = eps, nn.Parameter(torch.ones(d))
    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)
    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.attn = RMSNorm(d), MultiHeadAttention(d, h)
        self.n2, self.mlp = RMSNorm(d), SwiGLU(d, int(8 * d / 3))
    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))
```

</details>

<!-- crosslink:start -->
**Deep dives:** [[pytorch-internals]]
<!-- crosslink:end -->

<a id="sec-16-5"></a>
## 16.5 Rotary position embeddings (RoPE)

<details class="qa-answer">
<summary>Show reference implementation</summary>

```python
def rope(x, base=10000):
    # x: (B, H, T, D) with D even; rotate pairs (x[2i], x[2i+1])
    B, H, T, D = x.shape
    inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, device=x.device).float() / D))
    angles = torch.arange(T, device=x.device).float()[:, None] * inv_freq[None, :]  # (T, D/2)
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)
# apply to q and k (not v) before computing attention scores
```

</details>

<a id="sec-16-6"></a>
## 16.6 Sampling: temperature, top-k, top-p

<details class="qa-answer">
<summary>Show reference implementation</summary>

```python
def sample(logits, temperature=1.0, top_k=None, top_p=None):
    # logits: (V,)
    if temperature == 0:
        return int(torch.argmax(logits))
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, top_k).values[-1]
        logits[logits < kth] = float("-inf")
    if top_p is not None:
        sorted_logits, idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = probs.cumsum(-1)
        remove = cum - probs > top_p          # keep the token that crosses p
        sorted_logits[remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(0, idx, sorted_logits)
    return int(torch.multinomial(F.softmax(logits, -1), 1))
```

</details>

<a id="sec-16-7"></a>
## 16.7 Autoregressive generation with a KV cache (sketch)

<details class="qa-answer">
<summary>Show reference implementation</summary>

```python
@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens):
    past = None
    ids = prompt_ids                                 # (1, T)
    x = ids                                          # prefill: whole prompt
    for _ in range(max_new_tokens):
        logits, past = model(x, past_key_values=past)  # model appends to cache
        next_id = sample(logits[0, -1])
        ids = torch.cat([ids, torch.tensor([[next_id]])], dim=1)
        x = ids[:, -1:]                              # decode: only the new token
        if next_id == EOS_ID:
            break
    return ids
```

</details>

<a id="sec-16-8"></a>
## 16.8 Minimal BPE training

<details class="qa-answer">
<summary>Show reference implementation</summary>

```python
from collections import Counter

def get_pairs(words):
    pairs = Counter()
    for word, freq in words.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += freq
    return pairs

def merge(words, pair):
    a, b = pair
    out = {}
    for word, freq in words.items():
        new, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                new.append(a + b); i += 2
            else:
                new.append(word[i]); i += 1
        out[tuple(new)] = freq
    return out

def train_bpe(corpus, num_merges):
    words = Counter(tuple(w) + ("</w>",) for w in corpus.split())
    merges = []
    for _ in range(num_merges):
        pairs = get_pairs(words)
        if not pairs: break
        best = max(pairs, key=pairs.get)
        words = merge(words, best)
        merges.append(best)
    return merges
```

</details>

<a id="sec-16-9"></a>
## 16.9 LoRA linear layer

<details class="qa-answer">
<summary>Show reference implementation</summary>

```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))   # zero init
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale
```

</details>

<a id="sec-16-10"></a>
## 16.10 DPO loss

<details class="qa-answer">
<summary>Show reference implementation</summary>

```python
def dpo_loss(pi_chosen_logp, pi_rejected_logp, ref_chosen_logp, ref_rejected_logp, beta=0.1):
    # each arg: (B,) summed log-probs of the response tokens
    pi_logratio  = pi_chosen_logp  - pi_rejected_logp
    ref_logratio = ref_chosen_logp - ref_rejected_logp
    return -F.logsigmoid(beta * (pi_logratio - ref_logratio)).mean()
```

</details>

<a id="sec-16-11"></a>
## 16.11 Cosine top-k retrieval and reciprocal rank fusion

<details class="qa-answer">
<summary>Show reference implementation</summary>

```python
def top_k_cosine(query_vec, doc_matrix, k=5):
    q = query_vec / np.linalg.norm(query_vec)
    D = doc_matrix / np.linalg.norm(doc_matrix, axis=1, keepdims=True)
    scores = D @ q
    idx = np.argpartition(-scores, k)[:k]
    return idx[np.argsort(-scores[idx])], scores

def rrf(rankings, k=60):
    # rankings: list of ranked lists of doc ids
    scores = Counter()
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += 1.0 / (k + rank)
    return [d for d, _ in scores.most_common()]
```

</details>

<a id="sec-16-12"></a>
## 16.12 Simple text chunker with overlap

<details class="qa-answer">
<summary>Show reference implementation</summary>

```python
def chunk_tokens(tokens, size=512, overlap=64):
    step = size - overlap
    return [tokens[i:i + size] for i in range(0, max(len(tokens) - overlap, 1), step)]
```

</details>

<a id="sec-16-13"></a>
## 16.13 Minimal tool-calling agent loop

<details class="qa-answer">
<summary>Show reference implementation</summary>

```python
def run_agent(llm, tools: dict, user_msg, max_steps=10):
    messages = [{"role": "user", "content": user_msg}]
    for _ in range(max_steps):
        resp = llm(messages, tools=[t.schema for t in tools.values()])
        messages.append(resp.message)
        if not resp.tool_calls:
            return resp.message.content
        for call in resp.tool_calls:
            try:
                args = tools[call.name].validate(call.arguments)   # JSON schema check
                result = tools[call.name].run(**args)
            except Exception as e:
                result = f"ERROR: {e}"                            # let the model recover
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})
    return "Stopped: step limit reached."
```

</details>

<a id="sec-16-14"></a>
## 16.14 Other drills worth practicing

- Implement LayerNorm forward and backward by hand.
- Implement a tiny character-level GPT and train it (nanoGPT style).
- Implement beam search.
- Implement the pass@k estimator.
- Implement a k-means-based IVF index and compare recall vs brute force.
- Write a streaming JSON validator / repair loop for LLM output.
- Write an async batch client with rate limiting and retries (asyncio + semaphore + backoff).
- Classic DSA still appears: heaps (top-k), sliding window, tries (tokenizer/prefix), graphs (BFS for HNSW intuition), LRU cache (KV/prefix cache intuition).

<!-- crosslink:start -->
**Deep dives:** [[dynamic-programming]] · [[graph-algorithms]] · [[heap-patterns]] · [[two-pointers-sliding-window]]
<!-- crosslink:end -->

---

[← Part 15](guide-15-system-design.md) · [Guide Hub](index.md) · [Part 17 →](guide-17-cheat-sheet.md)
