#### The idea
Count, then select. A dictionary pass gives each query's count and latest time in the window, and a size-`k` heap picks the best `k` by one composite key. Negating the "larger is better" fields lets a single ascending order express all three rules.

#### A solution
```python
import heapq


def solve(log, now, window, k):
    count, last = {}, {}
    for t, query in log:
        if now - window < t <= now:
            count[query] = count.get(query, 0) + 1
            last[query] = max(last.get(query, t), t)
    return heapq.nsmallest(k, count, key=lambda q: (-count[q], -last[q], q))
```

#### What it costs
`O(n)` to count and `O(m log k)` to select, where `m` is the number of distinct queries in the window. Memory is `O(m)`. In a real service the log never fits in memory: a streaming system keeps per-minute buckets of counts, drops whole buckets as they leave the window, and approximates the counts of rare queries with a Count-Min sketch, but the ranking step is the same heap.

#### Pitfalls
- An off-by-one at the window edges: `now - window` is excluded, `now` is included.
- Using the latest time over the whole log instead of within the window.
- Breaking ties by first appearance: the spec asks for recency first, then string order.
