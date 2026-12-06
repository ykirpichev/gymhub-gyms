# Schedule a continuous batch

Write the scheduler of a simulated LLM server.

#### The server

- Requests arrive at random for 60 s. 80% are chat requests (a prompt of 100 to 600 tokens, 50 to 300 output tokens);
  20% are document requests (3,000 to 8,000 prompt tokens, 50 to 200 output tokens). The scheduler sees each prompt's
  length, never its output length.
- The KV cache holds **60,000 tokens**. A request uses one slot per prompt token prefilled so far, plus one per token it
  has generated.
- A step takes `6 ms + 0.035 ms × (prompt tokens prefilled in the step) + 0.06 ms × (requests decoding in the step)`.
  Every request whose prefill is complete decodes one token in each step, automatically. The step that completes a
  prefill also produces that request's first token.
- If a step would overflow the KV cache, the server **preempts** the most recently admitted running request: its cache
  is freed and it goes back to the front of the waiting queue, and must prefill its prompt and its generated tokens
  again before it continues.

#### Your class

```python
class Scheduler:
    def plan(self, now, waiting, running, kv_used, kv_capacity):
        return {"prefill": {request_id: tokens, ...}, "preempt": [request_id, ...]}
```

`plan` is called before every step. `waiting` (in arrival order) and `running` (requests holding KV cache, in
admission order) are lists of dicts with `id`, `arrival`, `prompt`, `prefilled`, `generated` and `to_prefill` (prompt
tokens still to prefill before it can decode: 0 for a request that is decoding). `kv_used` is the cache in use.

- `"prefill"` maps a request id to the number of tokens to prefill in this step. A waiting request named here is
  admitted (it joins `running`). Numbers beyond what a request still needs are cut to what it needs.
- `"preempt"` (optional) lists running requests to evict yourself before the step.

#### The SLO

A request is **good** when it finishes, its first token arrives within **2 s** of its arrival, and no gap between two of
its consecutive tokens is longer than **150 ms**. On each of four runs (three seeds at 9 requests per second, one at 10)
at least **95%** of requests must be good. The grader also reports the p99 TTFT, the p99 of each request's worst gap,
and the number of preemptions.

The starter admits requests in order while their whole prompt fits in the free cache, and prefills each prompt in a
single step.
