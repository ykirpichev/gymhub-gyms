# Incident 3150: long prompts never finish, and the server crashes under load

Two reports from the serving on-call, same week:

1. **Starvation.** Customers with long prompts (RAG, 6-12k tokens) waited minutes or timed out while
   short chat prompts went straight through. The scheduler admits the shortest waiting prompt that fits
   the step, so under steady chat traffic a long prompt is passed over forever.
2. **KV cache overflow.** Under load the engine crashed with `CUDA out of memory: KV cache block
   allocation failed`. The scheduler's block count was smaller than what the engine actually allocated.
   When a request did get preempted, it was usually the oldest one (closest to finishing), and it went
   to the back of the queue, behind requests that arrived minutes later.

The serving team wrote down the scheduling contract (README.md). `serving/scheduler.py` must follow it.
The engine (not part of this repo) calls `add()` when a request arrives and `step()` once per forward
pass, and runs exactly the plan `step()` returns.
