#### The idea
A cut `(S, T)` with `src ∈ S`, `dst ∈ T` costs the total capacity of edges from `S` to `T`. Every unit of flow must
cross from `S` to `T` at least once more than it crosses back, so **flow ≤ any cut**. After a maximum flow, let `S`
be the set of nodes reachable from `src` through edges with residual capacity left. Then:

- every edge leaving `S` is saturated (otherwise its head would be in `S`),
- every edge entering `S` carries 0 flow (otherwise its reverse residual edge would put its tail in `S`),

so the flow equals `cap(S, T)`: this cut is minimum, and that proves max-flow = min-cut.

```mermaid
flowchart LR
  subgraph S["S: reachable from src in the residual graph"]
    n0((0)) -- "4 (flow 3)" --> n1((1))
  end
  n0 == "2 (full)" ==> n2((2))
  n1 == "2 (full)" ==> n3((3))
  n1 == "1 (full)" ==> n2
  n2 -- "5 (flow 3)" --> n3
```

The example: max flow 5. In the residual graph `0 → 1` still has 1 unit, but everything out of `{0, 1}` is full, so
`S = {0, 1}` and the cut is the three thick links. Why is it the *smallest* source side? Take any minimum cut
`(S', T')`. Every edge leaving `S'` is saturated by every maximum flow, so no residual path ever leaves `S'`. Hence
`S ⊆ S'`. (Symmetrically, searching backwards from `dst` gives the largest source side.)

#### A solution
```python
from collections import deque


def solve(n, links, src, dst):
    to, cap, adj = [], [], [[] for _ in range(n)]
    for u, v, c in links:
        adj[u].append(len(to)); to.append(v); cap.append(c)
        adj[v].append(len(to)); to.append(u); cap.append(0)

    flow = 0
    while True:                                   # Dinic, as in the max flow exercise
        level = [-1] * n
        level[src] = 0
        queue = deque([src])
        while queue:
            u = queue.popleft()
            for e in adj[u]:
                if cap[e] > 0 and level[to[e]] < 0:
                    level[to[e]] = level[u] + 1
                    queue.append(to[e])
        if level[dst] < 0:
            break
        it = [0] * n
        path, u = [], src
        while True:
            if u == dst:
                f = min(cap[e] for e in path)
                for e in path:
                    cap[e] -= f
                    cap[e ^ 1] += f
                flow += f
                path, u = [], src
                continue
            edges = adj[u]
            while it[u] < len(edges):
                e = edges[it[u]]
                if cap[e] > 0 and level[to[e]] == level[u] + 1:
                    break
                it[u] += 1
            if it[u] < len(edges):
                path.append(edges[it[u]])
                u = to[edges[it[u]]]
            else:
                if not path:
                    break
                level[u] = -1
                e = path.pop()
                u = to[e ^ 1]
                it[u] += 1

    # The last BFS stopped before reaching dst: its levels mark exactly the residual-reachable set S.
    in_s = [lv >= 0 for lv in level]
    cut = [i for i, (u, v, c) in enumerate(links) if in_s[u] and not in_s[v]]
    return {"cost": flow, "links": cut}
```

#### What it costs
One max flow plus `O(n + m)` for the final search. The last BFS of Dinic already *is* that search, so the cut comes
for free.

Min cut shows up wherever you split things into two camps at the least cost: image segmentation (pixels to foreground
or background), project selection (take a project only with its prerequisites, maximize profit), and finding the
weakest links of a network. For the global min cut of an undirected graph (no fixed `src`/`dst`), Stoer–Wagner or
Karger's randomized contraction avoid `n` separate flow computations.

#### Pitfalls
- Collecting "saturated edges" instead of edges leaving `S`: a saturated edge deep inside `T` is not part of the cut.
- Searching from `src` in the **original** graph, or along edges with flow instead of residual capacity.
- Listing edges that enter `S`: they cost nothing to keep, and cutting them is not needed.
- Searching backwards from `dst` gives a valid minimum cut too, but the one with the **largest** `S`.
