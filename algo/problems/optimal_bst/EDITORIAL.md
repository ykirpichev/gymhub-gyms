#### The idea
**Interval DP.** The root splits the keys into two contiguous ranges, and the whole subtree under the root sits one
level deeper, which adds the range's total frequency once. So the best cost of a range depends only on the best costs
of smaller ranges. There are `O(n²)` ranges and `O(n)` roots per range: `O(n³)`.

```mermaid
flowchart TB
    R["root r: cost(i..j) = sum(i..j) + best left + best right"] --> L["keys i..r-1"]
    R --> Rt["keys r+1..j"]
```

Greedy fails: with `freq = [10, 9, 9]` the most frequent key `0` as root forces a chain, but root `1` puts
everything within depth 2.

#### A solution
```python
def solve(freq):
    n = len(freq)
    prefix = [0]
    for f in freq:
        prefix.append(prefix[-1] + f)
    # cost[i][j]: best for keys i..j-1 (half-open), cost[i][i] = 0
    cost = [[0] * (n + 1) for _ in range(n + 1)]
    for length in range(1, n + 1):
        for i in range(n - length + 1):
            j = i + length
            row_i = cost[i]
            best = min(row_i[r] + cost[r + 1][j] for r in range(i, j))
            row_i[j] = best + prefix[j] - prefix[i]
    return cost[0][n]
```

#### What it costs
`O(n³)` time and `O(n²)` memory. **Knuth's optimisation** cuts it to `O(n²)`: the best root of `i..j` lies between
the best roots of `i..j−1` and `i+1..j`, so each range scans only that window and the windows telescope. The same
interval shape solves matrix-chain ordering and polygon triangulation.

#### Pitfalls
- Putting the most frequent key at the root and recursing: it fails on `[10, 9, 9]`.
- Forgetting the `sum(i..j)` term, which is what makes deeper keys cost more.
- Filling the table row by row instead of by interval length, so a range reads a sub-range not yet computed.

#### Follow-ups
- Add Knuth's root window and check the answers stay the same while the time drops to `O(n²)`.
