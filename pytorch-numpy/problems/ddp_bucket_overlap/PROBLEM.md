# Buckets and overlap

The last gradient is ready, but the optimizer is still waiting for the network. Measure the part of communication that backward could not hide.

A model has parameters `0 .. n − 1` in registration order, with gradient sizes `sizes_mb[i]`. In this simplified version of DDP's bucketing:

1. Go through the parameters in **reverse** order (`n − 1` down to 0), adding each to the current bucket. When the bucket's total size reaches or exceeds `cap_mb`, close it and start a new one. A final, partly filled bucket is closed at the end.
2. During backward, parameter `i`'s gradient is ready at time `ready_ms[i]`. A bucket's all-reduce can start when all of its gradients are ready **and** the previous bucket's all-reduce has finished (one at a time, in bucket order). It takes `bucket size / mb_per_ms` milliseconds.

Write `solve(sizes_mb, ready_ms, cap_mb, mb_per_ms)` returning `[buckets, finish_ms, exposed_ms]`:

- `buckets`: lists of parameter indices, in bucket order, each in the order the parameters were added,
- `finish_ms`: when the last all-reduce finishes,
- `exposed_ms`: `finish_ms` minus the time the last gradient is ready: the communication the backward pass could not hide.

```
solve([10, 10, 10, 10], [30, 20, 10, 0], 20, 1)  ->  [[[3, 2], [1, 0]], 50.0, 20.0]
```

The backward pass produces parameter 3's gradient first. Bucket `[3, 2]` is ready at 10 ms and its 20 MB all-reduce runs 10 to 30 ms. Bucket `[1, 0]` is ready at 30 ms and runs 30 to 50 ms. The backward pass ended at 30 ms, so 20 ms of communication is exposed.

#### What interviewers look for

- Why reverse order: it matches the order in which backward produces gradients.
- The two constraints on a start time, `max(previous finish, last gradient ready)`.
- The trade-off in the cap: small buckets start early but pay per-call latency; large ones overlap less.

#### Follow-ups

- Which bucket's communication can never be hidden, and how does a smaller first bucket help? (DDP's first bucket is smaller for this reason.)
- What happens to overlap if the model's registration order is very different from its execution order?
- How does gradient accumulation with `no_sync` change this timeline?
