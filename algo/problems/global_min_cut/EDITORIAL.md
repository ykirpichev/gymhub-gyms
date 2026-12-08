#### The idea
Any minimum cut either separates the last two racks `s` and `t` of a phase, in which case the phase found one as good,
or it keeps them together, in which case merging them loses nothing. So the best phase cut over `n − 1` phases is the
global minimum. With an array for the "connection to the added set" each phase is `O(n²)`, for `O(n³)` total; a
heap makes it `O(nm + n² log n)` on sparse graphs.

Karger's contraction is the randomized cousin: one run is `O(n²)` but succeeds only with probability about `2/n²`,
so it needs many runs; Karger-Stein shares the early contractions between runs and gets `O(n² log³ n)`.

```mermaid
flowchart LR
    A["phase: order racks by tightest connection"] --> B["last rack t: cut(t) is a min s–t cut"]
    B --> C["best = min(best, cut(t))"]
    C --> D["merge t into s"]
    D --> A
```

#### A solution
```python
def solve(n, links):
    cap = [[0] * n for _ in range(n)]
    for u, v, w in links:
        if u != v:
            cap[u][v] += w
            cap[v][u] += w
    alive = list(range(n))
    best = float("inf")
    while len(alive) > 1:
        tight = {v: 0 for v in alive}        # connection of each outside rack to the added set
        prev = last = None
        while tight:
            v = max(tight, key=tight.get)
            weight = tight.pop(v)
            prev, last = last, v
            row = cap[v]
            for u in tight:
                tight[u] += row[u]
        best = min(best, weight)             # last rack alone against the rest
        for u in alive:                      # merge `last` into `prev`
            cap[prev][u] += cap[last][u]
            cap[u][prev] = cap[prev][u]
        cap[prev][prev] = 0
        alive.remove(last)
    return best
```

#### What it costs
`O(n³)` time and `O(n²)` memory. For comparison, `n − 1` max-flow computations from a fixed rack also find the global
minimum cut, at a much larger constant.

#### Pitfalls
- Running one s-t max flow: it finds the best cut separating two chosen racks, not the best cut overall.
- Running Karger's contraction a fixed small number of times: it is right only with some probability.
- Forgetting to add parallel links, or counting self-loops.
