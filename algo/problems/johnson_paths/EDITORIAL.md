#### The idea
**Johnson's algorithm** pays for Bellman-Ford once, `O(n · m)`, then runs Dijkstra from each source on reweighted,
non-negative hops, `O(m log n)` each. For all pairs on a sparse graph that is `O(n · m log n)` against Floyd-Warshall's
`O(n³)`. Potentials reappear elsewhere: A* search uses a heuristic as a potential, and min-cost flow keeps reduced
costs non-negative the same way.

```mermaid
flowchart LR
    A["virtual source q, 0-hops to all"] --> B["Bellman-Ford: h[v] = d(q, v)"]
    B --> C["w' = w + h[u] − h[v] ≥ 0"]
    C --> D["Dijkstra from each query source"]
    D --> E["d(s, t) = d'(s, t) − h[s] + h[t]"]
```

#### A solution
```python
import heapq


def solve(n, edges, queries):
    h = [0] * n                                # distances from the virtual source
    for _ in range(n + 1):
        changed = False
        for u, v, w in edges:
            if h[u] + w < h[v]:
                h[v] = h[u] + w
                changed = True
        if not changed:
            break
    else:
        return []                              # still changing: a negative cycle
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w + h[u] - h[v]))
    answers, cache = [], {}
    for s, t in queries:
        if s not in cache:
            dist = [None] * n
            heap = [(0, s)]
            while heap:
                d, u = heapq.heappop(heap)
                if dist[u] is not None:
                    continue
                dist[u] = d
                for v, w in adj[u]:
                    if dist[v] is None:
                        heapq.heappush(heap, (d + w, v))
            cache[s] = dist
        d = cache[s][t]
        answers.append(None if d is None else d - h[s] + h[t])
    return answers
```

#### What it costs
`O(n · m)` for the potentials, plus `O(m log n)` per distinct source: about `150 · 3,000 · log 600` heap steps on
the benchmark, against `216` million steps for Floyd-Warshall on 600 services. Memory is `O(n + m)` plus one distance
array per cached source.

#### Pitfalls
- Adding the same constant to every hop: routes with more hops get penalised more, so the answers change.
- Forgetting to undo the reweighting: the answer is `d'(s, t) − h[s] + h[t]`.
- Running Dijkstra again for a source already seen in an earlier query.
- Starting Bellman-Ford from one service instead of a virtual source: unreachable services get no potential.
