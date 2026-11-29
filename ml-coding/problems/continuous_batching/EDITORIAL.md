#### Approach

A step loop with a waiting queue sorted by arrival and a dict of running requests to their remaining steps. Admission
happens at the start of a step, work in the middle, retirement at the end; the order of those three is what makes the
finish times well defined. The loop keeps stepping through idle time when nothing has arrived yet.

#### What it shows

In the first test a static batch of two would hold the second slot for 10 steps and then run the last two requests
together: finish times `[10, 10, 12, 12]` if results are returned when the batch ends, against `[10, 2, 4, 6]` here.
Throughput and especially the latency of short requests improve, because no slot idles while work is waiting. Real
schedulers add a **token budget** per step (prefill tokens are much heavier than decode tokens), chunk long prefills,
and preempt when the KV cache runs out.

**Interview focus:** the order of admit, run and retire; why static batching wastes slots.
