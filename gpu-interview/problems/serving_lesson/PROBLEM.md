# Serving LLMs: where to practise

LLM serving comes up in almost every ML systems loop: prefill against decode, the KV cache, batching, speculative
decoding, and the numbers behind a latency target. GymHub teaches it once, in one place, so you do not meet the same
lesson four times. Work through it in this order:

1. **[Deep dive: serving LLMs at scale](#/gym/llm-fundamentals/serving_lesson)** (LLM and GenAI fundamentals): the
   numbers. TTFT, TPOT and goodput, how many sequences fit, what prefill and a decode step cost, speculative decoding's
   real speedup, number formats and parallelism for serving.
2. **[Deep dive: an inference engine in code](#/gym/llm-fundamentals/inference_code_lesson)** (LLM and GenAI
   fundamentals): the mechanisms, written small enough to test. A paged KV allocator, prefix caching with LRU eviction,
   continuous against static batching, the speculative accept rule, and quantization scales.
3. **[Serving LLMs at scale](#/gym/ml-system-design/mlsd_llm_serving_lesson)** (ML system design): the design round.
   The request path, cost per million tokens, what to do when TTFT spikes, a capacity plan, and full written designs.
4. **[Serving LLMs under an SLO](#/gym/slo/serving_lesson)** (Meet the SLO): schedulers under load, in a simulator,
   graded on whether they meet the latency target.

On a GPU, the **[LLM gym](#/gym/llm/llm_attention_lesson)** has the decode step itself: attention against a padded
KV cache and a paged one, and speculative acceptance on batched CUDA tensors, benchmarked.

#### What interviewers look for

- The two phases and their bottlenecks, said without prompting: prefill is compute-bound and sets TTFT; decode is
  memory-bound and sets TPOT.
- A KV-cache size computed on the spot from the model config, and the concurrency it allows.
- Why continuous batching and a paged KV cache go together, and what the scheduler does when memory runs out.
- Goodput, not raw throughput, as the thing to maximize.
