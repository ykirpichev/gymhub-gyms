#### The idea
Try every segment length and evaluate the formula. With `n` layers that is `O(n²)` work, nothing for any real
network.

#### A solution
```python
def solve(sizes: list[int]) -> list[int]:
    n = len(sizes)
    best = None
    for k in range(1, n + 1):
        segments = [sizes[s:s + k] for s in range(0, n, k)]
        peak = sum(seg[-1] for seg in segments) + max(sum(seg) for seg in segments)
        if best is None or peak < best[1]:
            best = [k, peak]
    if best is None:
        raise ValueError("Provide at least one layer")
    return best
```

#### Why √n
For `n` equal layers of size 1, the peak is about $n/k + k$, smallest at $k = \sqrt{n}$, where it is $2\sqrt{n}$
instead of `n`. That is the classic result: $O(\sqrt{n})$ activation memory for one extra forward pass. Real
frameworks place boundaries at module edges (one transformer block per checkpoint), which is close to this with
`k = 1` block and the block's internals recomputed.

#### Pitfalls
- Forgetting that the last segment can be shorter.
- Counting the recomputation in time but not the boundary activations in memory, or the other way round.
