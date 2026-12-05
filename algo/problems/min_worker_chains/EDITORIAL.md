#### The idea
A set of chains that covers every task once is the same as a set of chosen edges in which every task has **at most one
chosen out-edge and at most one chosen in-edge**: follow the chosen edges and you walk a chain; in a DAG they cannot
close into a cycle. A cover with `e` chosen edges has `n − e` chains. So minimize chains ⇔ maximize chosen edges ⇔
**maximum matching** in the split graph:

```mermaid
flowchart LR
  subgraph OUT["hands off (left)"]
    o0["0"]
    o1["1"]
    o2["2"]
    o3["3"]
  end
  subgraph IN["receives (right)"]
    i1["1"]
    i2["2"]
    i3["3"]
    i4["4"]
    i5["5"]
  end
  o0 == matched ==> i1
  o0 --> i2
  o1 == matched ==> i3
  o2 --> i3
  o2 == matched ==> i5
  o3 == matched ==> i4
```

Four matched edges, six tasks: `6 − 4 = 2` workers. Reading the matching back gives the chains: `0→1→3→4` and
`2→5`.

This is the vertex-disjoint path cover. If a worker could **skip over** tasks (any path, not just direct edges), first
take the transitive closure; then the answer is the size of the largest **antichain** (Dilworth's theorem), still via
matching.

#### A solution
```python
from collections import deque


def solve(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    nxt = [-1] * n                                 # left u -> right v
    prv = [-1] * n                                 # right v -> left u
    for u in range(n):
        for v in adj[u]:
            if prv[v] == -1:
                nxt[u], prv[v] = v, u
                break
    INF = float("inf")
    while True:                                    # Hopcroft-Karp phases
        dist = [INF] * n
        queue = deque(u for u in range(n) if nxt[u] == -1)
        for u in queue:
            dist[u] = 0
        found = False
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                w = prv[v]
                if w == -1:
                    found = True
                elif dist[w] == INF:
                    dist[w] = dist[u] + 1
                    queue.append(w)
        if not found:
            break
        it = [0] * n
        for start in range(n):
            if nxt[start] != -1:
                continue
            stack = [start]
            while stack:
                u = stack[-1]
                if it[u] == len(adj[u]):
                    dist[u] = INF
                    stack.pop()
                    continue
                v = adj[u][it[u]]
                it[u] += 1
                w = prv[v]
                if w == -1:
                    for x in stack:
                        y = adj[x][it[x] - 1]
                        nxt[x], prv[y] = y, x
                    break
                if dist[w] == dist[u] + 1:
                    stack.append(w)
    return n - sum(1 for v in nxt if v != -1)
```

#### What it costs
`O(E·√V)` with Hopcroft–Karp. The reduction itself is linear.

The same split-node trick turns many "chains" questions into matching: the fewest vehicles to serve timed trips (an
edge when one vehicle can do trip `b` after trip `a`), the fewest pipeline replicas for a set of request streams, or
the minimum number of increasing sequences that partition a partial order.

#### Pitfalls
- Running the matching on the DAG itself instead of on the split bipartite graph: a node is then "used" once, not
  once as a sender and once as a receiver.
- Counting matched edges per task and returning the wrong side: the answer is `n − matching`, not the matching size.
- Taking the transitive closure when chains must follow direct edges: that answers a different question (and is
  `O(n³)` besides).
- Duplicate edges are harmless; they must not be matched twice.
