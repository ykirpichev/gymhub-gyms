#### The idea
Two passes. Bucketing is a greedy walk in reverse registration order. The timeline is a single server queue:
each bucket waits for its own gradients and for the network, whichever comes later.

#### A solution
```python
def solve(
    sizes_mb: list[float],
    ready_ms: list[float],
    cap_mb: float,
    mb_per_ms: float,
) -> list[float | list[list[int]]]:
    buckets, current, total = [], [], 0.0
    for i in range(len(sizes_mb) - 1, -1, -1):
        current.append(i)
        total += sizes_mb[i]
        if total >= cap_mb:
            buckets.append(current)
            current, total = [], 0.0
    if current:
        buckets.append(current)
    t = 0.0
    for bucket in buckets:
        start = max(t, max(ready_ms[i] for i in bucket))
        t = start + sum(sizes_mb[i] for i in bucket) / mb_per_ms
    last_ready = max(ready_ms) if ready_ms else 0.0
    return [buckets, float(t), float(t - last_ready)]
```

#### What it shows
With one big bucket, nothing starts until backward ends, so every millisecond of communication is exposed.
With small buckets, most of it hides behind the backward pass and only the last bucket's transfer remains.
Real DDP uses about 25 MB buckets: big enough to amortize each collective's latency (which this model ignores),
small enough to overlap. When exposed time is large, profile it: the NCCL kernels in a trace that start after
the last backward kernel are the exposed part.

#### Pitfalls
- Bucketing in registration order: the first bucket would wait for the very last gradient.
- Starting a bucket as soon as its gradients are ready, ignoring that the previous all-reduce still holds the
  network.
