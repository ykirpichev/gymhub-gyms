#### The idea
Process nodes in order of their final distance. A min-heap holds `(distance, node)` candidates. Pop the smallest; if it
is stale (a shorter distance was already found), skip it; otherwise relax its outgoing edges, pushing any improved
neighbour. With non-negative weights, the first time a node is popped its distance is final, because every other path
to it would go through a node at least as far away.

```mermaid
flowchart LR
    A["heap: (0, src)"] --> B["pop smallest (d, u)"]
    B --> C{"d > dist[u]?"}
    C -- "yes, stale" --> B
    C -- no --> D["for each edge u→v, w: if d + w < dist[v], update and push"]
    D --> B
```

#### A solution
```python
import heapq


def solve(n, edges, src):
    graph = [[] for _ in range(n)]
    for u, v, w in edges:
        graph[u].append((v, w))
    INF = float("inf")
    dist = [INF] * n
    dist[src] = 0
    heap = [(0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue                       # stale entry: u was already settled closer
        for v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return [-1 if d == INF else d for d in dist]
```

<details><summary>The same in C++</summary>

```cpp
#include <functional>
#include <queue>
#include <utility>
#include <vector>
using namespace std;

vector<long long> solve(int n, vector<vector<int>>& edges, int src) {
    // Compressed adjacency lists (CSR): offsets per node, then (target, weight) pairs.
    vector<int> start(n + 1, 0);
    for (const auto& e : edges) start[e[0] + 1]++;
    for (int u = 0; u < n; ++u) start[u + 1] += start[u];
    vector<pair<int, int>> adj(edges.size());
    vector<int> fill(start.begin(), start.end() - 1);
    for (const auto& e : edges) adj[fill[e[0]]++] = {e[1], e[2]};

    const long long UNSETTLED = -1;
    vector<long long> dist(n, UNSETTLED);
    vector<long long> best(n, -1);  // best tentative distance pushed so far
    using Item = pair<long long, int>;
    priority_queue<Item, vector<Item>, greater<Item>> heap;
    heap.push({0, src});
    best[src] = 0;
    while (!heap.empty()) {
        auto [d, u] = heap.top();
        heap.pop();
        if (dist[u] != UNSETTLED) continue;  // stale entry
        dist[u] = d;
        for (int i = start[u]; i < start[u + 1]; ++i) {
            auto [v, w] = adj[i];
            long long nd = d + w;
            if (dist[v] == UNSETTLED && (best[v] < 0 || nd < best[v])) {
                best[v] = nd;
                heap.push({nd, v});
            }
        }
    }
    return dist;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::cmp::Reverse;
use std::collections::BinaryHeap;

// Dijkstra with a binary heap and lazy deletion: a popped entry that is worse than the
// node's best distance is stale and skipped.
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>, src: usize) -> Vec<i64> {
    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
    for &(u, v, w) in &edges {
        adj[u].push((v, w));
    }
    let mut dist = vec![i64::MAX; n];
    let mut heap = BinaryHeap::new();
    dist[src] = 0;
    heap.push(Reverse((0i64, src)));
    while let Some(Reverse((d, u))) = heap.pop() {
        if d > dist[u] {
            continue;
        }
        for &(v, w) in &adj[u] {
            let nd = d + w;
            if nd < dist[v] {
                dist[v] = nd;
                heap.push(Reverse((nd, v)));
            }
        }
    }
    dist.into_iter().map(|d| if d == i64::MAX { -1 } else { d }).collect()
}
```

</details>

#### What it costs
`O((n + m) log m)` with this lazy-deletion heap: each edge pushes at most one entry. A decrease-key heap (Fibonacci) is
`O(m + n log n)` in theory and slower in practice. Zero-weight and 0/1 graphs can use a deque (0-1 BFS); negative
weights need Bellman-Ford. In C++, `priority_queue<pair<long long,int>, vector<...>, greater<>>` and an adjacency list
in CSR form (offsets plus one flat edge array) is the fast version; keep distances in `long long`.

#### Pitfalls
- Marking a node visited when it is **pushed** instead of when it is popped: the first path found is not always the
  shortest (the "trap" test).
- Not skipping stale heap entries, which re-relaxes edges and can blow up the running time.
- Building the graph as an adjacency matrix: `O(n²)` memory for 100,000 nodes.
- Treating the graph as undirected.
