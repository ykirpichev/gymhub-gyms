#### The idea
Every question about a sorted array that asks "where does this value go?" is one of two binary searches:

- **lower bound**: the first index whose value is `>= x` (`bisect_left`);
- **upper bound**: the first index whose value is `> x` (`bisect_right`).

Values equal to `x` sit between the two. So the lines with `lo <= t <= hi` are exactly the indices
`[lower_bound(lo), upper_bound(hi))`, and their count is the difference.

```mermaid
flowchart LR
    A["3 5 5 8 12 12 12 20"] --> B["lower_bound(5) = 1"]
    A --> C["upper_bound(12) = 7"]
    B --> D["count = 7 - 1 = 6"]
    C --> D
```

#### A solution
```python
from bisect import bisect_left, bisect_right


def solve(timestamps, queries):
    out = []
    for lo, hi in queries:
        if lo > hi:
            out.append(0)
        else:
            out.append(bisect_right(timestamps, hi) - bisect_left(timestamps, lo))
    return out
```

Writing the search by hand, with the same convention as the lesson's `first_true`:

```python
def lower_bound(a, x):            # first i with a[i] >= x, or len(a)
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] >= x:
            hi = mid
        else:
            lo = mid + 1
    return lo
```

`upper_bound` is the same with `a[mid] > x`.

#### What it costs
`O(log n)` per query, `O(q log n)` in all, with no extra memory. A scan per query is `O(n · q)`, about 4 · 10^10 steps
for the benchmark. If the queries came sorted too, a two-pointer sweep would answer them all in `O(n + q)`.

#### Pitfalls
- Using `bisect_left` for both ends: the lines equal to `hi` are then missed.
- Returning a negative count when `lo > hi` (`bisect_right(hi) - bisect_left(lo)` is negative there).
- Hand-written searches that mix inclusive and exclusive `hi`: pick one convention and keep it.

#### Follow-ups
- Return the first timestamp at or after each query time, or `None`. (That is `timestamps[lower_bound(t)]`.)
- Timestamps arrive in a stream and queries interleave with inserts: what structure keeps both `O(log n)`?
