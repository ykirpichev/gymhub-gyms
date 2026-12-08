#### The idea
**Floyd-Warshall** is a three-line dynamic program over the set of allowed intermediate services. Updating the table in
place is safe, because during round `k` the entries `dist[i][k]` and `dist[k][j]` cannot improve (a route to `k` gains
nothing by passing through `k`). It handles negative hops as long as no cycle is negative; `dist[i][i] < 0` is
exactly a negative cycle through `i`.

```mermaid
flowchart LR
    I["i"] -->|"dist[i][k]"| K["k"]
    K -->|"dist[k][j]"| J["j"]
    I -->|"dist[i][j]"| J
```

#### A solution
```python
def solve(n, edges):
    INF = float("inf")
    dist = [[INF] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0
    for u, v, w in edges:
        if w < dist[u][v]:
            dist[u][v] = w
    for k in range(n):
        row_k = dist[k]
        for i in range(n):
            via = dist[i][k]
            if via != INF:
                dist[i] = [a if a <= via + b else via + b for a, b in zip(dist[i], row_k)]
        if any(dist[i][i] < 0 for i in range(n)):
            return []
    return [[None if d == INF else d for d in row] for row in dist]
```

#### What it costs
`O(n³)` time and `O(n²)` memory, whatever the number of hops. On a sparse mesh, `n` runs of Dijkstra after Johnson's
reweighting (the next exercise) cost `O(n · m log n)`, which is much less when `m` is close to `n`.

#### Pitfalls
- Putting the `k` loop inside: the recurrence then reads entries that are not yet final.
- Adding to `∞`, or to a C++ `LLONG_MAX` sentinel, and overflowing.
- Keeping the first of several parallel hops instead of the cheapest.
