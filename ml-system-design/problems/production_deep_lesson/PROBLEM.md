# Lesson: running ML systems in production

Most of the design round is about the model. The last ten minutes, and most of the job, are about what happens when
the system meets real traffic: a slow shard, a traffic spike, a bill that doubled, a model that started saying things
it should not. Strong candidates raise these before the interviewer does.

##### Tail latency and fan-out

A request that fans out to 100 shards (an index, a feature store, an embedding service) is as slow as its slowest
shard. If each shard is slow 1% of the time, the request is slow ${1 - 0.99^{100} = 63\%}$ of the time. The tools,
from *The Tail at Scale*:

- **hedged requests**: send a second copy to another replica if the first has not answered by the 95th percentile;
- **timeouts with partial results**: rank the candidates you have rather than wait for all of them;
- **fallbacks**: a cached or simpler result (popular items, the previous model, a smaller LLM) when a dependency fails;
- **load shedding**: reject or degrade low-priority work early when queues grow, instead of serving everyone late.

##### Spending less per request

```mermaid
flowchart LR
  Q["request"] --> C{"cache hit? (exact or semantic)"}
  C -- yes --> A["cached answer"]
  C -- no --> S["small model"]
  S --> D{"confident?"}
  D -- yes --> R["answer"]
  D -- no --> L["large model"]
  L --> R
```

- **Cascades and routing**: a cheap model answers what it can; a confidence score or a trained router escalates the
  rest. The threshold is chosen on a labelled set so that accuracy stays above a target at the lowest cost (the first
  exercise). FrugalGPT-style cascades cut LLM costs severalfold on many tasks.
- **Caching**: exact caches for repeated requests; **semantic caches** match a new prompt to a previous one by
  embedding similarity, which saves more but can return an answer to a subtly different question, so the similarity
  threshold needs its own evaluation.
- **Batching and right-sizing**: offline work (re-scoring a catalogue, labelling) runs in large batches on cheaper
  capacity; online work gets the latency budget.

##### Rate limits and quotas

Per-tenant **token buckets** (a bucket of capacity `C` refilled at `r` units per second; a request is admitted if it
can pay its cost) bound bursts and long-run rates at the same time. For LLM APIs the cost is tokens, not requests, so
one tenant's 100k-token prompts cannot starve others' short ones. Quotas and fair queuing sit behind the limiter.

##### Shipping a model safely

The rollout path from the evaluation track (offline → shadow → canary → A/B → ramp) needs a **decision rule** for the
canary, or it is theatre. Compare the canary's error rate, latency and key prediction statistics with the baseline's
over the same window; wait for a minimum sample; roll back automatically if a guardrail is significantly worse.
Keep the previous model **warm** so rollback takes seconds, and version models, features and data together so any
prediction can be reproduced.

##### Guardrails for LLM applications

| layer | what it does |
|---|---|
| input checks | prompt-injection and jailbreak classifiers, PII detection, topic allow-lists |
| retrieval and tools | permission checks per user, tool allow-lists, human confirmation for irreversible actions |
| output checks | toxicity and policy classifiers, grounding checks against sources, format validation |
| monitoring | sampled human review, user reports, LLM-as-judge scores on live traffic, drift in refusal rates |

Guardrails add latency and false refusals; measure both, and run the cheap checks first.

##### When a model regresses

A good incident answer has an order: detect (alerts on business metrics and model health), **mitigate first** (roll
back or fall back, before you understand the cause), then diagnose (what changed: model, features, data, traffic,
upstream service), fix, and write a review that adds the missing alert or test.

##### Where to go next
- Dean and Barroso, *The Tail at Scale* (CACM 2013).
- Chen, Zaharia, Zou, *FrugalGPT* (2023), on LLM cascades.
- Google SRE book, chapters on handling overload and on postmortems.
