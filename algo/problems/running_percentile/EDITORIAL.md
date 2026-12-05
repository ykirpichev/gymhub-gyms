#### The idea
Two heaps that meet at rank `r`. The max-heap holds the `r` smallest values and the min-heap holds the rest, so the boundary between them is the percentile. Each arrival changes the content of one heap by one value and changes `r` by at most one, so a constant number of heap moves restores the invariant.

#### A solution
```python
import heapq


def solve(stream, p):
    low, high, out = [], [], []          # low: max-heap of negatives; high: min-heap
    for n, x in enumerate(stream, start=1):
        if low and x <= -low[0]:
            heapq.heappush(low, -x)
        else:
            heapq.heappush(high, x)
        r = (p * n + 99) // 100
        while len(low) > r:
            heapq.heappush(high, -heapq.heappop(low))
        while len(low) < r:
            heapq.heappush(low, -heapq.heappop(high))
        out.append(-low[0])
    return out
```

#### What it costs
`O(log n)` per value, `O(n log n)` in total, and `O(n)` memory. Production systems do not keep every value: they compute p99 over sliding windows with mergeable sketches (t-digest, HDR histograms, DDSketch) that trade a small relative error for constant memory. Knowing the exact two-heap version tells you what those sketches approximate, and why "p99 of p99s" across servers is not the p99 of the fleet.

#### Pitfalls
- Using the "linear interpolation" definition (NumPy's default): the spec asks for nearest rank, which always returns an observed value.
- Computing `ceil(p * n / 100)` with floats: `p * n / 100` can land on `x.0000001` and round up one rank too far. Use integer arithmetic.
- Rebalancing to keep the heaps equal in size, as for the median: the split point here is `r`, not `n / 2`.
