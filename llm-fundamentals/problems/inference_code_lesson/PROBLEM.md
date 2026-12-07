# Lesson: what an inference engine does between two tokens

A serving engine such as vLLM, SGLang or TensorRT-LLM is a scheduler and a memory manager wrapped around a model. The
model runs one forward pass per step; everything that makes the server fast happens around it. Each section below is
one exercise in this track. The [previous track](#/gym/llm-fundamentals/serving_lesson) did the arithmetic (how many
sequences fit, what a step costs); this one writes the code that gets there.

##### Search: greedy, sampling, beam

Greedy decoding takes the most likely token at each step. Sampling draws from the (tempered, truncated) distribution.
**Beam search** keeps the `k` best partial sequences by total log-probability: at each step it extends every beam by
every token and keeps the best `k` of the `k · V` candidates. It can find a sequence whose *first* token is not the
greedy choice but whose total is higher, which is why it helps translation and constrained tasks; for open-ended
chat it produces bland, repetitive text, so chat models sample.

##### Quantization arithmetic

Symmetric integer quantization with `b` bits stores `q = round(w / s)` clipped to `[-(2^(b-1) - 1), 2^(b-1) - 1]`
and reconstructs `w ≈ q · s`. The scale is chosen from the largest magnitude it must cover: `s = max|w| / 127` for
int8. The **granularity** of `s` is the whole game:

| granularity | one scale per | effect |
|---|---|---|
| per tensor | the matrix | one outlier crushes every other weight to a few levels |
| per channel | output row | standard for int8 weights |
| per group | 32 to 128 weights | standard for int4 weights (GPTQ, AWQ, GGUF `Q4_K`) |

The rounding error is at most `s / 2` per weight, so a smaller group means a smaller `s` and less error, at the cost
of storing more scales (for int4 with groups of 128 and FP16 scales: 0.125 extra bits per weight). Activations have
outliers in a few fixed channels, which is why weight-only int4 is easy and activation int8 needs tricks such as
SmoothQuant.

##### Speculative decoding

Decoding is memory-bound: one token per forward pass, and the pass reads every weight. A small **draft** model
proposes `k` tokens cheaply; the **target** model scores all of them in one forward pass (as cheap as one token, since
the weights are read once). Then, for each proposed token `x` in order, with draft probability `p(x)` and target
probability `q(x)`:

1. accept it with probability `min(1, q(x) / p(x))`;
2. on the first rejection, sample a replacement from the residual `max(0, q − p)`, normalized, and stop;
3. if all `k` were accepted, sample one more token from the target's next distribution (a free bonus token).

This rule makes the output distributed **exactly** as if the target had sampled alone: speculative decoding is lossless,
not an approximation. The speedup depends on the acceptance rate `α`; the expected number of tokens per target pass is
$(1 - \alpha^{k+1}) / (1 - \alpha)$.

##### Paged KV cache

Reserving a contiguous cache of the maximum length for every request wastes most of the memory: most requests are
short, and nobody knows the length in advance. **PagedAttention** splits the cache into fixed blocks (for example 16
tokens) and gives each sequence a **block table**, like virtual memory: logical block `j` of a sequence maps to any
physical block. Memory is allocated a block at a time as the sequence grows, and freed when it finishes. Waste drops
to less than one block per sequence, so many more sequences fit in a batch.

When a sequence needs a block and none is free, the scheduler **preempts** someone: it frees that sequence's blocks
and later either recomputes its prefix or swaps the blocks back from CPU memory. Appends are all-or-nothing, so a
sequence is never left half-grown. Admission control decides how many new requests to start so that preemption stays
rare.

```mermaid
flowchart LR
  subgraph seqA["sequence A: 40 tokens"]
    a0["logical 0"] --> p7["physical 7"]
    a1["logical 1"] --> p2["physical 2"]
    a2["logical 2 (8 of 16 used)"] --> p9["physical 9"]
  end
  subgraph seqB["sequence B: 20 tokens"]
    b0["logical 0"] --> p4["physical 4"]
    b1["logical 1 (4 of 16 used)"] --> p0["physical 0"]
  end
```

##### Prefix caching

Requests often share a prefix: the same system prompt, the same few-shot examples, the earlier turns of a chat. If a
full block's keys and values depend only on the tokens up to the end of that block, a hash of that prefix identifies
the block, and a later request with the same prefix can reuse it instead of recomputing the prefill. vLLM's automatic
prefix caching and SGLang's radix tree both work this way. Only **full** blocks are shared, and the hash must cover the
whole prefix, not just the block's own tokens (the same 16 tokens after a different prefix have different keys and
values).

The cache cannot grow forever: cached blocks that no running sequence uses sit in an **LRU** list and are evicted,
least recently used first, when memory is needed. A lookup walks a request's blocks from the start and stops at the
first miss, because every later block's key includes the missed one.

##### Continuous batching

A static batch runs until its longest request finishes; short requests hold their slots idle. **Continuous** (or
in-flight, iteration-level) batching re-forms the batch every step: a finished request leaves immediately and a waiting
one joins at the next step. Throughput on mixed lengths goes up several times, and the latency of short requests drops
the most. Modern engines also split long prefills into chunks and mix them into decode steps (chunked prefill), so a
long prompt does not stall everybody else's next token.

##### Where to go next
- *Efficient Memory Management for Large Language Model Serving with PagedAttention* (Kwon et al.), *Fast Inference from
  Transformers via Speculative Decoding* (Leviathan et al.), *Orca* (Yu et al.) for iteration-level scheduling.
- [Serving LLMs at scale](#/gym/ml-system-design/mlsd_llm_serving_lesson) in the ML system design course puts these
  pieces into a design-round answer, and [Serving LLMs under an SLO](#/gym/slo/serving_lesson) in Meet the SLO grades
  a scheduler against latency targets in a simulator.
- On a GPU, the [LLM gym](#/gym/llm/llm_attention_lesson) runs the decode step itself against padded and paged KV
  caches, benchmarked.
