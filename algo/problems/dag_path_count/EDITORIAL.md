#### The idea
Shortest paths, longest paths and path counts are all easy on a DAG for the same reason: a **topological order**
lets you finish every node before anything that depends on it. The recurrence here is

`ways[src] = 1`,   `ways[v] = Σ ways[u]` over the edges `u → v` (each parallel edge counts separately).

```mermaid
flowchart LR
  s(["0 · 1"]) --> a(["1 · 1"])
  s --> b(["2 · 1"])
  a --> c(["3 · 3"])
  b --> c
  b --> c
  c --> t(["4 · 4"])
  a --> t
```

Each node is labelled `stage · ways`. Stage 3 collects 1 from stage 1 and 1 from each of the two edges out of stage 2.
Swap the sum for `max` or `min` (plus edge weights) and you have the critical path or a shortest path on a DAG; swap it
for a boolean `or` and you have reachability. The DP skeleton does not change.

#### A solution
```python
from collections import deque

MOD = 1_000_000_007


def solve(n, edges, src, dst):
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    ways = [0] * n
    ways[src] = 1
    queue = deque(i for i in range(n) if indeg[i] == 0)
    while queue:
        u = queue.popleft()
        w = ways[u]
        for v in adj[u]:
            if w:
                ways[v] = (ways[v] + w) % MOD
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return ways[dst]
```

The whole graph is ordered, not just the part reachable from `src`: stages that `src` cannot reach simply keep
`ways = 0` and push nothing.

#### What it costs
`O(n + m)` time and memory. If the graph might contain a cycle, Kahn's algorithm tells you: fewer than `n` stages get
popped. With a cycle on some route the count would be infinite.

#### Pitfalls
- Collapsing parallel edges (an adjacency **set**): each one is a separate route.
- Reducing only at the end: Python's integers will not overflow, but they grow to tens of thousands of digits and every
  addition gets slow. In C++ or NumPy they overflow silently.
- A recursive memoized DFS from `src` is correct but hits the recursion limit on a 100,000-stage chain.
- Starting the queue from `src` only: stages that `src` cannot reach still feed in-degrees of stages it can reach, and
  those stages never get popped.
