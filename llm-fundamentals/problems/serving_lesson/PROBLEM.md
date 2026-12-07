# Lesson: from a model to an endpoint

Training is a throughput problem; serving is a throughput problem under latency constraints, with traffic you do not
control. This is GymHub's one home for LLM serving: this track does the numbers, and the next one,
[an inference engine in code](#/gym/llm-fundamentals/inference_code_lesson), builds the mechanisms (paging, prefix
caching, continuous batching, speculative sampling). The ML system design course turns both into
[the design round](#/gym/ml-system-design/mlsd_llm_serving_lesson).

##### What users feel, and what you pay for

| metric | definition | typical target for chat |
|---|---|---|
| TTFT (time to first token) | queueing + prefill of the prompt | under 0.5 to 1 s |
| TPOT / ITL (time per output token) | time between streamed tokens, one decode step | under 50 ms (faster than reading) |
| end-to-end latency | TTFT + TPOT × output tokens | depends on the length |
| throughput | output tokens per second per GPU | what the cost per token comes from |
| goodput | requests per second that **meet** the latency targets | what you should maximize |

Raising the batch size raises throughput and TPOT together, so the operating point is the largest batch whose TPOT
still meets the target.

##### How many sequences fit

After the weights, the remaining memory holds KV caches. With `kv_bytes_per_token = 2 · layers · kv_heads · head_dim
· bytes_per_element`:

$$\text{max sequences} = \left\lfloor \frac{\text{memory} \cdot \text{utilization} - \text{weights}}{\text{kv bytes per token} \cdot \text{context}} \right\rfloor$$

For Llama 3 8B in BF16 (128 KiB per token) on one 80 GB GPU at 90% utilization and 4k tokens per sequence, that is
104 sequences; at 32k tokens, 13. Long context costs concurrency linearly, and concurrency is throughput.

##### Prefill and decode costs

- **Prefill** of `P` tokens costs about `2 · N · P` FLOPs (plus attention's `O(P²)`) and is compute-bound: an 8B model
  prefilling 2,000 tokens on an H100 at 50% utilization takes about 65 ms. TTFT grows linearly with the prompt.
- **Decode** reads the weights and every active cache each step and is memory-bound (previous track), so TPOT depends on
  model bytes, cache bytes and batch.

Mixing them hurts: a long prefill in the same step as 100 decodes delays all 100 tokens. Engines use **chunked
prefill** (split a long prompt across steps under a per-step token budget) or **disaggregated serving**: separate
prefill GPUs and decode GPUs, with the KV cache transferred between them. Each pool is then sized and parallelized for
its own bottleneck, at the cost of moving the cache over the network.

##### Speculative decoding, honestly

The expected number of tokens per target pass with `k` drafted tokens and acceptance rate `α` is
$E = (1 - \alpha^{k+1})/(1 - \alpha)$, but each round also pays for `k` draft passes. With a draft step costing `c` of
a target step,

$$\text{speedup} = \frac{E}{k\,c + 1}$$

so there is a best `k`: more drafted tokens help only while the acceptance probability of the next one exceeds what
drafting it costs. Speculation helps most at small batch (decode is memory-bound and the target has idle compute) and
fades at large batch, where the verification FLOPs are no longer free. Variants avoid a separate draft model: extra
decoding heads (Medusa), a feature-level draft (EAGLE), or n-gram lookup in the prompt.

##### Number formats for serving

| format | bytes per weight | notes |
|---|---|---|
| BF16 | 2 | the baseline |
| FP8 (E4M3), per-channel or per-tensor scales | 1 | native on Hopper and Blackwell; weights and activations; near-lossless for most models |
| INT8 weights (W8A16) | 1 | good on older GPUs |
| INT4 weights (GPTQ, AWQ), groups of 128 | about 0.56 | weight-only; best for memory-bound, small-batch serving |
| NVFP4 / MXFP4 | about 0.56 | Blackwell; weights and activations in 4 bits with block scales |

A KV cache in FP8 halves cache bytes and doubles concurrency, often with negligible quality loss.

##### Parallelism for serving

Tensor parallelism splits the weights, so each GPU reads fewer bytes per step: it **lowers TPOT** and is the standard
for models that do not fit on one GPU. Pipeline parallelism raises throughput but not single-request latency. The price is two
all-reduces of the hidden state per layer, each moving about `2 · (t − 1)/t` times the activation bytes per GPU over
`t` GPUs, which is only cheap inside an NVLink domain; so the usual layout is tensor parallelism within a node and
pipeline or expert parallelism across nodes. For MoE models, expert parallelism with large batches keeps every expert
busy, at the price of an all-to-all that routes tokens to their experts. Replicas behind a load balancer (with routing
that keeps a user's prefix on the same replica for prefix-cache hits) scale throughput.

##### Where to go next
- [Serving LLMs under an SLO](#/gym/slo/serving_lesson) in Meet the SLO: write the scheduler (batch size, chunked
  prefill, admission) and watch a simulator grade it on TTFT and TPOT under real load.
- *DistServe* (Zhong et al.) and *Splitwise* (Patel et al.) for disaggregation; *SARATHI* (Agrawal et al.) for chunked
  prefill; the vLLM and SGLang documentation for the engines.
