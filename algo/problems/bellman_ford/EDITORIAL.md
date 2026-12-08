#### The idea
**Bellman-Ford** is dynamic programming over path length: `d_i(v) = min(d_{i−1}(v), min over edges (u, v) of
d_{i−1}(u) + w)`. Updating in place only speeds this up. With no negative cycle the values stop at the true distances
after at most `n − 1` rounds; with one reachable, they keep falling forever, which is exactly what round `n` detects.
Negative cycles out of reach never get a finite distance, so they never relax.

```mermaid
flowchart LR
    A["dist = [0, ∞, ...]"] --> B["relax every edge"]
    B -->|"changed and round < n"| B
    B -->|"no change"| C["done"]
    B -->|"still changing in round n"| D["negative cycle: []"]
```

#### A solution
```python
def solve(n, edges, source):
    INF = float("inf")
    dist = [INF] * n
    dist[source] = 0
    for _ in range(n):
        changed = False
        for u, v, w in edges:
            du = dist[u]
            if du != INF and du + w < dist[v]:
                dist[v] = du + w
                changed = True
        if not changed:
            return [None if d == INF else d for d in dist]
    return []                  # still changing after n rounds: a reachable negative cycle
```

#### What it costs
`O(n · m)` time in the worst case and `O(n)` memory; the early stop makes typical graphs far faster. A round can
change a distance at most `n − 1` times before the values settle, which is why round `n` is the test. The queue-based
variant (SPFA) only relaxes edges out of regions that changed, but has the same worst case.

#### Pitfalls
- Running Dijkstra: with negative edges it can settle a region too early.
- Relaxing from regions whose distance is still unknown (`∞ + w`).
- Returning `[]` for a negative cycle that `source` cannot reach.
- A 32-bit `int` distance plus a negative weight underflowing in C++.
