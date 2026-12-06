# DistributedSampler by hand

Write `solve(n, num_replicas, rank, drop_last)` that returns the list of dataset indices rank `rank` gets from a `DistributedSampler` over a dataset of `n` samples, with `shuffle=False`:

1. Start from `indices = [0, 1, ..., n − 1]`.
2. If `drop_last` is false: each rank gets `ceil(n / num_replicas)` samples. Extend the list to `num_samples × num_replicas` by repeating it from the beginning (as many times as needed, cutting the last repeat short).
3. If `drop_last` is true: each rank gets `floor(n / num_replicas)` samples. Cut the list to `num_samples × num_replicas`.
4. Rank `r` takes `indices[r::num_replicas]`.

```
solve(10, 4, 2, False)  ->  [2, 6, 0]
```

Ten samples on four ranks: the list is padded to 12 with indices 0 and 1, and rank 2 takes positions 2, 6 and 10.

#### What interviewers look for

- Why padding exists at all: every rank must run the same number of steps, or the all-reduce hangs.
- That padding duplicates a few samples, which slightly biases evaluation metrics computed this way.

#### Follow-ups

- With `shuffle=True`, why must every rank use the same seed, and why call `set_epoch`?
- How would you evaluate on exactly the `n` samples across ranks, without duplicates?
- What happens when `n < num_replicas`?
