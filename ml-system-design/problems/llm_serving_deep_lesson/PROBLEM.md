# Lesson: inside an LLM inference server

The "Serving LLMs at scale" track sized a replica: KV bytes per token, concurrent sequences, the memory-bound decode
step and cost per token. A deeper round asks how the server actually achieves those numbers and what you would change
when it does not.

##### Paged KV memory

Reserving `max_len` tokens of KV cache per request wastes most of the memory, because most requests stop early.
**PagedAttention** (vLLM) stores the cache in fixed-size **blocks** (for example 16 tokens) and keeps a block table per
sequence, like virtual memory. A sequence takes a new block only when its last one fills, so waste is under one block
per sequence. When memory runs out mid-generation, the scheduler **preempts** a sequence: frees its blocks and later
recomputes its prefix (or swaps the blocks to CPU memory). Admission control decides how many new requests to start
so that preemption stays rare.

##### Prefix caching

Many requests share a long prefix: the system prompt, few-shot examples, a document being asked about, or the earlier
turns of a chat. If the KV blocks of that prefix are kept and found again, the prefill for those tokens is skipped
entirely. Servers identify a block by a hash of **all tokens up to the end of that block** (so a block is reused only
when the whole prefix before it matches), keep cached blocks in an LRU list, and evict them when memory is needed for
running sequences. SGLang organises the same idea as a radix tree. Routers that send requests with the same prefix
to the same replica raise hit rates further.

<figure class="diagram"><svg viewBox="0 0 640 200" width="640" role="img" aria-label="Two requests sharing cached prefix blocks">
<rect x="20" y="30" width="110" height="40" class="d-a"/>
<rect x="135" y="30" width="110" height="40" class="d-a"/>
<rect x="250" y="30" width="110" height="40" class="d-b"/>
<rect x="365" y="30" width="110" height="40" class="d-box"/>
<text x="75" y="55" class="d-text" text-anchor="middle">system prompt 1</text>
<text x="190" y="55" class="d-text" text-anchor="middle">system prompt 2</text>
<text x="305" y="55" class="d-text" text-anchor="middle">document A</text>
<text x="420" y="55" class="d-text" text-anchor="middle">question 1</text>
<rect x="20" y="120" width="110" height="40" class="d-a"/>
<rect x="135" y="120" width="110" height="40" class="d-a"/>
<rect x="250" y="120" width="110" height="40" class="d-b"/>
<rect x="365" y="120" width="110" height="40" class="d-box"/>
<text x="75" y="145" class="d-text" text-anchor="middle">system prompt 1</text>
<text x="190" y="145" class="d-text" text-anchor="middle">system prompt 2</text>
<text x="305" y="145" class="d-text" text-anchor="middle">document A</text>
<text x="420" y="145" class="d-text" text-anchor="middle">question 2</text>
<text x="490" y="55" class="d-muted">request 1: computes 4 blocks</text>
<text x="490" y="145" class="d-muted">request 2: 3 hits, computes 1</text>
<text x="20" y="190" class="d-muted">A block is reused only if every token before it matches: same system prompt and same document.</text>
</svg>
<figcaption>Coloured blocks are found in the cache by the hash of their whole prefix. Request 2 prefills only its question.</figcaption></figure>

##### Speculative decoding

Decode is memory-bound: reading the weights once costs the same whether the step checks one token or five. A small
**draft** model proposes $\gamma$ tokens; the large model scores all of them in one forward pass and accepts the
longest prefix that agrees with what it would have sampled (with a rejection rule that leaves the output
distribution exactly unchanged), plus one token of its own. If each draft token is accepted with probability
$\alpha$, a verification step yields on average

$$E[\text{tokens}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}$$

and costs $\gamma c + 1$ large-model steps, where $c$ is the draft's cost relative to the target. The speedup is the
ratio, and it has a best $\gamma$: too few draft tokens waste the verifier, too many are rejected. Variants replace
the draft model with extra heads on the target (Medusa, EAGLE) or with n-gram lookup in the prompt.

##### Quantisation

| what | typical format | saves | watch out for |
|---|---|---|---|
| weights | INT8, FP8, INT4 with group scales (GPTQ, AWQ) | memory and decode bandwidth | quality on reasoning and code; outlier channels |
| KV cache | FP8 | doubles sequences per GPU | long-context quality |
| activations | FP8 (on Hopper and later) | prefill compute | needs scaling per tensor or block |

A 4-bit weight with an FP16 scale for each group of 128 costs ${4 + 16/128 = 4.125}$ bits.

##### Splitting a model over GPUs

```mermaid
flowchart LR
  TP["tensor parallel: split every matrix across GPUs in a node"] --> TPc["all-reduce twice per layer; needs NVLink"]
  PP["pipeline parallel: layers in stages on different GPUs or nodes"] --> PPc["point-to-point activations; bubbles at small batch"]
  EP["expert parallel: MoE experts on different GPUs"] --> EPc["all-to-all token routing; load imbalance"]
  DP["data parallel: whole replicas"] --> DPc["no communication; needs the model to fit"]
```

Tensor parallelism cuts per-token latency (each GPU reads only its slice of the weights) but adds two all-reduces of
the hidden state per layer, which is only cheap inside an NVLink domain. Pipeline parallelism crosses nodes cheaply
but adds latency per stage. A common layout is TP within a node, PP or EP across nodes, and data parallel replicas
for throughput.

##### Scheduling for latency targets

Serving is judged by **goodput**: requests per second that meet both the time-to-first-token (TTFT) and
time-per-output-token (TPOT) targets, not raw tokens per second. The scheduler's levers are the batch size, chunked
prefill (bounding how much prefill joins each step), priorities (interactive before batch jobs), admission control
and preemption, and **disaggregation**: separate prefill and decode GPU pools, with the KV cache sent from one to the
other, so each can be sized to its own target.

##### Where to go next
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023).
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (2023), for RadixAttention.
- Leviathan, Kalman, Matias, *Fast Inference from Transformers via Speculative Decoding* (2023).
- Zhong et al., *DistServe* (2024), and the "How to Scale Your Model" chapters on inference.
