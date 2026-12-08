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

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <climits>
#include <functional>
#include <queue>
#include <vector>
using namespace std;

// Successive shortest paths: Dijkstra on reduced costs with Johnson potentials.
vector<long long> solve(int n, vector<vector<int>>& links, int source, int sink, long long need) {
    vector<int> to;
    vector<long long> cap, cost;
    vector<vector<int>> adj(n);
    for (auto& l : links) {
        adj[l[0]].push_back(to.size()), to.push_back(l[1]), cap.push_back(l[2]), cost.push_back(l[3]);
        adj[l[1]].push_back(to.size()), to.push_back(l[0]), cap.push_back(0), cost.push_back(-l[3]);
    }
    const long long INF = LLONG_MAX / 4;
    vector<long long> potential(n, 0), dist(n);
    vector<int> via(n);
    long long flow = 0, total = 0;
    while (flow < need) {
        fill(dist.begin(), dist.end(), INF);
        dist[source] = 0;
        priority_queue<pair<long long, int>, vector<pair<long long, int>>, greater<>> heap;
        heap.push({0, source});
        while (!heap.empty()) {
            auto [d, u] = heap.top();
            heap.pop();
            if (d > dist[u]) continue;
            for (int e : adj[u]) {
                if (!cap[e]) continue;
                int v = to[e];
                long long nd = d + cost[e] + potential[u] - potential[v];
                if (nd < dist[v]) dist[v] = nd, via[v] = e, heap.push({nd, v});
            }
        }
        if (dist[sink] >= INF) break;
        for (int v = 0; v < n; ++v)
            if (dist[v] < INF) potential[v] += dist[v];
        long long push = need - flow;
        for (int v = sink; v != source; v = to[via[v] ^ 1]) push = min(push, cap[via[v]]);
        for (int v = sink; v != source; v = to[via[v] ^ 1]) cap[via[v]] -= push, cap[via[v] ^ 1] += push;
        flow += push;
        total += push * (potential[sink] - potential[source]);
    }
    return {flow, total};
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::cmp::Reverse;
use std::collections::BinaryHeap;

// Successive shortest paths: Dijkstra on reduced costs with Johnson potentials.
pub fn solve(n: usize, links: Vec<(usize, usize, i64, i64)>, source: usize, sink: usize, need: i64) -> Vec<i64> {
    let mut to = Vec::new();
    let mut cap = Vec::new();
    let mut cost = Vec::new();
    let mut adj = vec![Vec::new(); n];
    for &(u, v, c, w) in &links {
        adj[u].push(to.len());
        to.push(v);
        cap.push(c);
        cost.push(w);
        adj[v].push(to.len());
        to.push(u);
        cap.push(0);
        cost.push(-w);
    }
    const INF: i64 = i64::MAX / 4;
    let mut potential = vec![0i64; n];
    let mut dist = vec![INF; n];
    let mut via = vec![0usize; n];
    let (mut flow, mut total) = (0i64, 0i64);
    while flow < need {
        for d in dist.iter_mut() {
            *d = INF;
        }
        dist[source] = 0;
        let mut heap = BinaryHeap::new();
        heap.push(Reverse((0i64, source)));
        while let Some(Reverse((d, u))) = heap.pop() {
            if d > dist[u] {
                continue;
            }
            for &e in &adj[u] {
                if cap[e] == 0 {
                    continue;
                }
                let v = to[e];
                let nd = d + cost[e] + potential[u] - potential[v];
                if nd < dist[v] {
                    dist[v] = nd;
                    via[v] = e;
                    heap.push(Reverse((nd, v)));
                }
            }
        }
        if dist[sink] >= INF {
            break;
        }
        for v in 0..n {
            if dist[v] < INF {
                potential[v] += dist[v];
            }
        }
        let mut push = need - flow;
        let mut v = sink;
        while v != source {
            push = push.min(cap[via[v]]);
            v = to[via[v] ^ 1];
        }
        v = sink;
        while v != source {
            cap[via[v]] -= push;
            cap[via[v] ^ 1] += push;
            v = to[via[v] ^ 1];
        }
        flow += push;
        total += push * (potential[sink] - potential[source]);
    }
    vec![flow, total]
}
```

</details>

#### What it costs
`O(F · m log n)` time with `F` augmentations, `O(n + m)` memory. Bellman-Ford instead of Dijkstra works without
potentials but costs `O(F · n · m)`.

#### Pitfalls
- No reverse links, so a bad early path can never be undone and the cost comes out too high.
- Running Dijkstra on raw residual costs: reverse links are negative.
- Pushing one shard per path: `need` can be a million.
- Stopping at `need` without capping the last push at `need − moved`.
