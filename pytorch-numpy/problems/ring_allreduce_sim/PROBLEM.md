# Simulate a ring all-reduce

`p` ranks each hold a vector of the same length, divisible by `p`, split into `p` equal chunks numbered `0 .. p − 1`. Rank `r` sends only to rank `(r + 1) mod p`. The ring all-reduce runs `2(p − 1)` steps; in each step every rank sends one chunk at the same time, and all sends use the buffers **as they were at the start of the step**.

- **Reduce-scatter**, steps `s = 0 .. p − 2`: rank `r` sends chunk `(r − s) mod p`; the receiver **adds** it into its own copy of that chunk.
- **All-gather**, steps `t = 0 .. p − 2` (overall step `p − 1 + t`): rank `r` sends chunk `(r + 1 − t) mod p`; the receiver **replaces** its copy of that chunk.

After the reduce-scatter, rank `r` holds the fully summed chunk `(r + 1) mod p`; after the all-gather, every rank holds the full sum.

Write `solve(data, steps)` that runs the first `steps` steps (`0 ≤ steps ≤ 2(p − 1)`) and returns every rank's buffer as a list of lists of floats.

```
solve([[1, 2], [10, 20]], 1)  ->  [[1.0, 22.0], [11.0, 20.0]]
```

Two ranks, chunks of one element. Step 0: rank 0 sends chunk 0 (value 1) to rank 1, and rank 1 sends chunk 1 (value 20) to rank 0. Each adds what it receives.

#### What interviewers look for

- Taking a snapshot of what is sent before applying any receive in the same step.
- The chunk indices for both phases, and a check that after `p − 1` steps rank `r` owns the summed chunk `(r + 1) mod p`.
- The cost: `2(p − 1)` steps, each moving `N / p` per rank.

#### Follow-ups

- Why is a tree all-reduce better for small messages and a ring better for large ones?
- With 8 GPUs per machine and a slow network between machines, how do hierarchical all-reduces split the work?
- How does FSDP use the two halves of this algorithm separately?
