#### The idea
A **flow** assigns each edge a rate between 0 and its capacity, with "in = out" at every site except `src` and `dst`.
The **residual graph** says how the flow could still change: an edge `u → v` with capacity `c` carrying `f` offers
`c − f` more forward and `f` backwards (cancelling). An **augmenting path** is a `src ⇝ dst` path in the residual
graph; pushing its bottleneck along it raises the flow. The **max-flow min-cut theorem**: when no augmenting path is
left, the flow equals the capacity of some cut, so it is maximum.

<figure class="diagram">
<svg viewBox="0 0 580 170" width="580" role="img" aria-label="A greedy path s-a-b-t blocks the flow; the reverse residual edge b to a lets a second path cancel it">
<g class="d-line">
<line x1="44" y1="78" x2="146" y2="34"/><line x1="44" y1="92" x2="146" y2="136"/>
<line x1="160" y1="44" x2="160" y2="126"/>
<line x1="174" y1="34" x2="276" y2="78"/><line x1="174" y1="136" x2="276" y2="92"/>
</g>
<circle cx="30" cy="85" r="14" class="d-a"/><circle cx="160" cy="30" r="14" class="d-box"/>
<circle cx="160" cy="140" r="14" class="d-box"/><circle cx="290" cy="85" r="14" class="d-b"/>
<text x="30" y="90" class="d-text" text-anchor="middle">s</text><text x="160" y="35" class="d-text" text-anchor="middle">a</text>
<text x="160" y="145" class="d-text" text-anchor="middle">b</text><text x="290" y="90" class="d-text" text-anchor="middle">t</text>
<text x="86" y="46" class="d-muted">1</text><text x="86" y="132" class="d-muted">1</text><text x="166" y="89" class="d-muted">1 (a→b)</text>
<text x="228" y="46" class="d-muted">1</text><text x="228" y="132" class="d-muted">1</text>
<text x="330" y="40" class="d-text">greedy first path: s→a→b→t</text>
<text x="330" y="60" class="d-muted">now s→a and b→t are full: stuck at 1</text>
<text x="330" y="95" class="d-text">residual edge b→a (capacity 1)</text>
<text x="330" y="115" class="d-muted">path s→b→a→t cancels the a→b flow</text>
<text x="330" y="140" class="d-text d-bold">max flow 2 = s→a→t + s→b→t</text>
</svg>
<figcaption>Every edge has capacity 1. Without reverse edges, the first path found can leave the flow stuck at 1.</figcaption>
</figure>

**Dinic's algorithm** organizes the search in phases. Each phase runs a BFS from `src` to assign levels, then pushes
a **blocking flow** using only edges that go one level deeper, with a per-site pointer so a dead edge is never tried
twice in a phase. The `src`–`dst` distance strictly grows from phase to phase, so there are at most `V` phases.

#### A solution
```python
from collections import deque


def solve(n, links, src, dst):
    to, cap, adj = [], [], [[] for _ in range(n)]
    for u, v, c in links:
        adj[u].append(len(to)); to.append(v); cap.append(c)
        adj[v].append(len(to)); to.append(u); cap.append(0)   # partner edge: e ^ 1

    flow = 0
    while True:
        level = [-1] * n                                     # BFS: levels in the residual graph
        level[src] = 0
        queue = deque([src])
        while queue:
            u = queue.popleft()
            for e in adj[u]:
                if cap[e] > 0 and level[to[e]] < 0:
                    level[to[e]] = level[u] + 1
                    queue.append(to[e])
        if level[dst] < 0:
            return flow

        it = [0] * n                                         # blocking flow with an explicit path
        path, u = [], src
        while True:
            if u == dst:
                f = min(cap[e] for e in path)
                for e in path:
                    cap[e] -= f
                    cap[e ^ 1] += f
                flow += f
                path, u = [], src                            # pointers keep this phase's progress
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
            else:                                            # dead end: retreat and skip the edge into u
                if not path:
                    break
                level[u] = -1
                e = path.pop()
                u = to[e ^ 1]
                it[u] += 1
```

#### What it costs
Dinic is `O(V²·E)` in general, much faster in practice; on unit-capacity graphs it is `O(E·√V)`, which is
Hopcroft–Karp for bipartite matching. Edmonds–Karp (one BFS path at a time) is `O(V·E²)`. Plain Ford–Fulkerson with
DFS is `O(E·F)` for flow value `F` and can be very slow with large capacities.

Flow models a lot: bandwidth and replication, assignment with capacities, project selection (min cut), edge-disjoint
paths (unit capacities), and, with costs on edges, min-cost flow for transport and scheduling.

#### Pitfalls
- Forgetting reverse edges, or giving them the forward capacity (that models an undirected cable, which is a different
  problem).
- Merging parallel links into one dict entry and overwriting instead of adding capacities.
- Recursive DFS on a deep layered graph hits Python's recursion limit.
- Re-trying dead edges inside a phase (no `it[]` pointers): still correct, but the phase is no longer `O(V·E)`.
