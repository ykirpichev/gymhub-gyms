# Lesson: continuous batching and the KV cache

An LLM server is a loop. Each iteration (a **step**) runs the model once on the GPU for a batch of requests and
produces at most one new token for each of them. The scheduler decides, before each step, what goes into it.

##### Two kinds of work

- **Prefill** processes a request's prompt: all its tokens at once, as one large matrix multiply. It is compute-bound,
  so its cost grows with the number of prompt tokens: an 8,000-token prompt is a long step. It ends with the first
  output token.
- **Decode** produces one more token for a request that has finished prefill. It is memory-bound: each step reads the
  weights and every request's KV cache, so batching many decodes together is almost free per request.

##### The two numbers users feel

- **TTFT**, time to first token: from arrival until the first token appears. Dominated by waiting to be admitted and by
  prefill.
- **The gaps between tokens** (inter-token latency; TPOT is its average). Users read a stream: a 300 ms stall in the
  middle of a reply is visible even when the average gap is 20 ms. Every step that contains a long prefill stalls every
  decoding request in the batch.

##### Continuous batching

Static batching waits for a whole batch to finish before starting the next. **Continuous** (iteration-level) batching
lets requests join and leave at every step: a request that finishes frees its slot immediately, and a new one starts
prefill in the next step. This is what vLLM, SGLang, TensorRT-LLM and every modern server do.

##### Chunked prefill

To keep decodes flowing, split a long prompt into chunks of a fixed **token budget** per step (say 512 or 1,024 tokens)
and process one chunk per step, next to the running decodes. Each step's duration stays bounded, so the gaps between
tokens stay small, at the cost of a slightly later first token for the long prompt.

##### The KV cache limits concurrency

Every token a request has processed (prompt and generated) keeps its keys and values in GPU memory, the KV cache. Its
size per token is `2 × layers × kv_heads × head_dim × bytes per value`. The cache has a fixed capacity, and a request's
footprint keeps **growing** as it generates. Admit too many requests and the cache runs out mid-generation: the server
must **preempt** someone, free their cache and later recompute it from scratch, which wastes the GPU time spent on
them. A scheduler therefore admits new requests only while enough room is left for the running ones to grow.

```mermaid
flowchart LR
  W[Waiting queue] -->|admit if KV room| P[Prefill, in chunks]
  P --> D[Decode, one token per step]
  D -->|finished| F[Free KV cache]
  D -->|cache full| X[Preempt, recompute later]
  X --> W
```
