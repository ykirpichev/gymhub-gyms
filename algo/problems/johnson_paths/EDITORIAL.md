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

<details><summary>The same in C++</summary>

```cpp
#include <climits>
#include <functional>
#include <map>
#include <optional>
#include <queue>
#include <vector>
using namespace std;

// Johnson: potentials from Bellman-Ford with a virtual source, then Dijkstra per distinct query source.
vector<optional<long long>> solve(int n, vector<vector<int>>& edges, vector<vector<int>>& queries) {
    vector<long long> h(n, 0);
    bool settled = false;
    for (int round = 0; round <= n && !settled; ++round) {
        settled = true;
        for (auto& e : edges)
            if (h[e[0]] + e[2] < h[e[1]]) h[e[1]] = h[e[0]] + e[2], settled = false;
    }
    if (!settled) return {};
    vector<vector<pair<int, long long>>> adj(n);
    for (auto& e : edges) adj[e[0]].push_back({e[1], e[2] + h[e[0]] - h[e[1]]});
    const long long INF = LLONG_MAX;
    map<int, vector<long long>> cache;
    vector<optional<long long>> out;
    for (auto& q : queries) {
        int s = q[0], t = q[1];
        auto it = cache.find(s);
        if (it == cache.end()) {
            vector<long long> dist(n, INF);
            priority_queue<pair<long long, int>, vector<pair<long long, int>>, greater<>> heap;
            dist[s] = 0;
            heap.push({0, s});
            while (!heap.empty()) {
                auto [d, u] = heap.top();
                heap.pop();
                if (d > dist[u]) continue;
                for (auto [v, w] : adj[u])
                    if (d + w < dist[v]) dist[v] = d + w, heap.push({dist[v], v});
            }
            it = cache.emplace(s, move(dist)).first;
        }
        long long d = it->second[t];
        out.push_back(d == INF ? optional<long long>() : optional<long long>(d - h[s] + h[t]));
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

// Johnson: potentials from Bellman-Ford with a virtual source, then Dijkstra per distinct query source.
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>, queries: Vec<(usize, usize)>) -> Vec<Option<i64>> {
    let mut h = vec![0i64; n];
    let mut settled = false;
    for _ in 0..=n {
        settled = true;
        for &(u, v, w) in &edges {
            if h[u] + w < h[v] {
                h[v] = h[u] + w;
                settled = false;
            }
        }
        if settled {
            break;
        }
    }
    if !settled {
        return Vec::new();
    }
    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
    for &(u, v, w) in &edges {
        adj[u].push((v, w + h[u] - h[v]));
    }
    let mut cache: HashMap<usize, Vec<Option<i64>>> = HashMap::new();
    let mut out = Vec::with_capacity(queries.len());
    for &(s, t) in &queries {
        let dist = cache.entry(s).or_insert_with(|| {
            let mut dist: Vec<Option<i64>> = vec![None; n];
            let mut heap = BinaryHeap::new();
            heap.push(Reverse((0i64, s)));
            while let Some(Reverse((d, u))) = heap.pop() {
                if dist[u].is_some() {
                    continue;
                }
                dist[u] = Some(d);
                for &(v, w) in &adj[u] {
                    if dist[v].is_none() {
                        heap.push(Reverse((d + w, v)));
                    }
                }
            }
            dist
        });
        out.push(dist[t].map(|d| d - h[s] + h[t]));
    }
    out
}
```

</details>

#### What it costs
`O(n · m)` for the potentials, plus `O(m log n)` per distinct source: about `150 · 3,000 · log 600` heap steps on
the benchmark, against `216` million steps for Floyd-Warshall on 600 services. Memory is `O(n + m)` plus one distance
array per cached source.

#### Pitfalls
- Adding the same constant to every hop: routes with more hops get penalised more, so the answers change.
- Forgetting to undo the reweighting: the answer is `d'(s, t) − h[s] + h[t]`.
- Running Dijkstra again for a source already seen in an earlier query.
- Starting Bellman-Ford from one service instead of a virtual source: unreachable services get no potential.
