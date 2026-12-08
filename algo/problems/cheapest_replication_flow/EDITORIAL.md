#### The idea
**Successive shortest paths** is optimal because it keeps an invariant: after each augmentation the current flow is
the cheapest flow of its size (no negative cycle in the residual graph). Potentials keep the reduced costs
non-negative, so each step is one Dijkstra: `O(F · m log n)` for `F` augmentations. Each augmentation saturates a
link, so `F` is usually far below `need`. Network simplex and cost scaling are the fast industrial methods; the same
model routes traffic, schedules jobs and solves assignment (the next exercise).

```mermaid
flowchart LR
    A["potentials p = 0"] --> B["Dijkstra on w + p[u] − p[v]"]
    B -->|"sink unreachable"| E["done"]
    B --> C["p += dist; push the bottleneck"]
    C --> D["cost += pushed · (p[sink] − p[source])"]
    D --> B
```

#### A solution
```python
import heapq


def solve(n, links, source, sink, need):
    # residual graph: edge i and its reverse i ^ 1
    to, cap, cost, adj = [], [], [], [[] for _ in range(n)]
    for u, v, c, w in links:
        for a, b, cc, ww in ((u, v, c, w), (v, u, 0, -w)):
            adj[a].append(len(to))
            to.append(b); cap.append(cc); cost.append(ww)
    INF = float("inf")
    potential = [0] * n                      # costs start non-negative, so 0 is a valid potential
    flow = total = 0
    while flow < need:
        dist = [INF] * n
        via = [-1] * n
        dist[source] = 0
        heap = [(0, source)]
        while heap:                          # Dijkstra on reduced costs cost + p[u] - p[v] >= 0
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            for e in adj[u]:
                if cap[e] > 0:
                    v = to[e]
                    nd = d + cost[e] + potential[u] - potential[v]
                    if nd < dist[v]:
                        dist[v], via[v] = nd, e
                        heapq.heappush(heap, (nd, v))
        if dist[sink] == INF:
            break                            # no more room from source to sink
        for v in range(n):
            if dist[v] < INF:
                potential[v] += dist[v]
        push, v = need - flow, sink          # bottleneck of the cheapest path
        while v != source:
            e = via[v]
            push = min(push, cap[e])
            v = to[e ^ 1]
        v = sink
        while v != source:
            e = via[v]
            cap[e] -= push
            cap[e ^ 1] += push
            v = to[e ^ 1]
        flow += push
        total += push * (potential[sink] - potential[source])
    return [flow, total]
```

#### What it costs
`O(F · m log n)` time with `F` augmentations, `O(n + m)` memory. Bellman-Ford instead of Dijkstra works without
potentials but costs `O(F · n · m)`.

#### Pitfalls
- No reverse links, so a bad early path can never be undone and the cost comes out too high.
- Running Dijkstra on raw residual costs: reverse links are negative.
- Pushing one shard per path: `need` can be a million.
- Stopping at `need` without capping the last push at `need − moved`.
