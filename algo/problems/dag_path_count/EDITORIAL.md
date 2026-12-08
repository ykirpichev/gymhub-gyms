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

<details><summary>The same in C++</summary>

```cpp
#include <vector>
using namespace std;

// Count paths in topological order (Kahn): ways[v] += ways[u] for every edge u -> v, mod 1e9+7.
long long solve(int n, vector<vector<int>>& edges, int src, int dst) {
    const long long MOD = 1'000'000'007;
    vector<vector<int>> adj(n);
    vector<int> indeg(n, 0);
    for (auto& e : edges) adj[e[0]].push_back(e[1]), ++indeg[e[1]];
    vector<long long> ways(n, 0);
    ways[src] = 1;
    vector<int> queue;
    for (int i = 0; i < n; ++i)
        if (indeg[i] == 0) queue.push_back(i);
    for (size_t h = 0; h < queue.size(); ++h) {
        int u = queue[h];
        for (int v : adj[u]) {
            ways[v] = (ways[v] + ways[u]) % MOD;
            if (--indeg[v] == 0) queue.push_back(v);
        }
    }
    return ways[dst];
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Count paths in topological order (Kahn): ways[v] += ways[u] for every edge u -> v, mod 1e9+7.
pub fn solve(n: usize, edges: Vec<(usize, usize)>, src: usize, dst: usize) -> i64 {
    const MOD: i64 = 1_000_000_007;
    let mut adj = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    for &(u, v) in &edges {
        adj[u].push(v);
        indeg[v] += 1;
    }
    let mut ways = vec![0i64; n];
    ways[src] = 1;
    let mut queue: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut h = 0;
    while h < queue.len() {
        let u = queue[h];
        h += 1;
        for &v in &adj[u] {
            ways[v] = (ways[v] + ways[u]) % MOD;
            indeg[v] -= 1;
            if indeg[v] == 0 {
                queue.push(v);
            }
        }
    }
    ways[dst]
}
```

</details>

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
