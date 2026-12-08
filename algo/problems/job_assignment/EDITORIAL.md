#### The idea
The assignment problem is a linear program whose dual has exactly these potentials, and the Hungarian algorithm keeps
the dual feasible while growing the primal (the matching). Each added row costs `O(n²)` with the `minv` array, so the
whole is `O(n³)`. It is also min-cost flow on a bipartite graph with unit capacities, which is how general solvers
see it.

```mermaid
flowchart LR
    A["add job i"] --> B["alternating search over tight pairs"]
    B -->|"stuck"| C["shift potentials by the least slack"]
    C --> B
    B -->|"free node found"| D["flip the path: one more job assigned"]
```

#### A solution
```python
def solve(cost):
    n = len(cost)
    INF = float("inf")
    u = [0] * (n + 1)                        # potentials of jobs (rows), 1-based
    v = [0] * (n + 1)                        # potentials of nodes (columns)
    match = [0] * (n + 1)                    # match[j]: the row assigned to column j (0: none)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        match[0] = i                         # add row i, grow alternating paths from it
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = match[j0], INF, 0
            row = cost[i0 - 1]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):           # shift potentials so a new tight edge appears
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while j0:                            # flip the alternating path
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
    return sum(cost[match[j] - 1][j - 1] for j in range(1, n + 1))
```

#### What it costs
`O(n³)` time and `O(n)` extra memory. Min-cost flow solves it too, as does an auction algorithm (good in parallel); the
LP view gives the lower bound `Σ u + Σ v` for free.

#### Pitfalls
- Assigning each job its cheapest node greedily: conflicts make it suboptimal.
- Running the textbook `O(n⁴)` version (recomputing slacks from scratch each step): too slow at 300.
- Mixing 0-based and 1-based indices in the e-maxx formulation.
