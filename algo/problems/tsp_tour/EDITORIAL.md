#### The idea
**Held-Karp** is dynamic programming over subsets: `2^(n−1) · (n − 1)` states, each with `O(n)` choices of the
previous centre, for `O(2^n · n²)` time. At `n = 15` that is about 7 million steps, against 87 billion orders for
brute force. TSP is NP-hard, so nothing polynomial is known; exponential DP, branch and bound, and heuristics such as
2-opt are what practice uses.

```mermaid
flowchart LR
    A["best[S - {j}][i]"] -->|"+ dist[i][j]"| B["best[S][j]"]
    B --> C["answer = min best[all][j] + dist[j][0]"]
```

#### A solution
```python
def solve(dist):
    n = len(dist)
    if n == 1:
        return 0
    m = n - 1                                   # centres 1..n-1 are bits 0..m-1
    INF = float("inf")
    best = [[INF] * m for _ in range(1 << m)]
    for j in range(m):
        best[1 << j][j] = dist[0][j + 1]
    for mask in range(1, 1 << m):
        row = best[mask]
        for j in range(m):
            here = row[j]
            if here == INF:
                continue
            dj = dist[j + 1]
            for k in range(m):
                if not mask >> k & 1:
                    nxt = best[mask | 1 << k]
                    cost = here + dj[k + 1]
                    if cost < nxt[k]:
                        nxt[k] = cost
    full = best[(1 << m) - 1]
    return min(full[j] + dist[j + 1][0] for j in range(m))
```

#### What it costs
`O(2^n · n²)` time and `O(2^n · n)` memory: fine to about `n = 20` in a compiled language, hopeless beyond. The
version above pushes forward from each state instead of pulling into it, which skips unreachable states cheaply.

#### Pitfalls
- Using nearest neighbour as if it were exact: it fails on small asymmetric cases.
- Assuming `dist` is symmetric: travel times here may differ by direction.
- Forgetting the last leg back to centre `0`.
