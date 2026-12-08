#### The idea
**Rerooting** turns "a tree DP for every possible root" into two passes. Root the tree once. Bottom-up, compute
`size[v]` and `down[v]` = the sum of distances from `v` to its subtree. Top-down, move the root across one edge at a
time and update the answer in `O(1)`:

<figure class="diagram">
<svg viewBox="0 0 520 150" width="520" role="img" aria-label="Moving the root from p to c across an edge of weight w">
<rect x="20" y="20" width="200" height="110" rx="8" class="d-fill"/>
<rect x="300" y="20" width="200" height="110" rx="8" class="d-a"/>
<circle cx="190" cy="75" r="16" class="d-box"/><circle cx="330" cy="75" r="16" class="d-box"/>
<line x1="206" y1="75" x2="314" y2="75" class="d-line"/>
<text x="190" y="80" class="d-text" text-anchor="middle">p</text><text x="330" y="80" class="d-text" text-anchor="middle">c</text>
<text x="260" y="68" class="d-muted" text-anchor="middle">w</text>
<text x="90" y="45" class="d-text" text-anchor="middle">n − size[c] nodes</text>
<text x="90" y="110" class="d-muted" text-anchor="middle">each gets w farther</text>
<text x="420" y="45" class="d-text" text-anchor="middle">size[c] nodes</text>
<text x="420" y="110" class="d-muted" text-anchor="middle">each gets w closer</text>
</svg>
<figcaption>answer[c] = answer[p] + w · (n − size[c]) − w · size[c] = answer[p] + w · (n − 2 · size[c]).</figcaption>
</figure>

In the example, rooting at 1 gives `answer[1] = 10`; crossing the link of latency 2 to worker 0 (`size[0] = 1` when
rooted at 1) gives `10 + 2·(5 − 2) = 16`.

#### A solution
```python
from collections import deque


def solve(n, edges):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    parent = [-1] * n
    up_w = [0] * n                       # latency to the parent
    order = [0]
    seen = [False] * n
    seen[0] = True
    queue = deque([0])
    while queue:                         # BFS order: parents before children
        u = queue.popleft()
        for v, w in adj[u]:
            if not seen[v]:
                seen[v] = True
                parent[v], up_w[v] = u, w
                order.append(v)
                queue.append(v)

    size = [1] * n
    down = [0] * n
    for v in reversed(order[1:]):        # bottom-up
        p = parent[v]
        size[p] += size[v]
        down[p] += down[v] + up_w[v] * size[v]

    answer = [0] * n
    answer[0] = down[0]
    for v in order[1:]:                  # top-down: move the root across one edge
        answer[v] = answer[parent[v]] + up_w[v] * (n - 2 * size[v])
    return answer
```

<details><summary>The same in C++</summary>

```cpp
#include <vector>
using namespace std;

// Rerooting: one pass bottom-up gives subtree sizes and the distance sum from the root; moving the
// root from p to its child v changes every distance by +w for the n - size[v] nodes outside v's
// subtree and by -w for the size[v] inside.
vector<long long> solve(int n, vector<vector<int>>& edges) {
    vector<vector<pair<int, int>>> adj(n);
    for (auto& e : edges) adj[e[0]].push_back({e[1], e[2]}), adj[e[1]].push_back({e[0], e[2]});
    vector<int> parent(n, -1), order{0};
    vector<long long> up_w(n, 0);
    vector<char> seen(n, 0);
    seen[0] = 1;
    for (size_t h = 0; h < order.size(); ++h)
        for (auto [v, w] : adj[order[h]])
            if (!seen[v]) seen[v] = 1, parent[v] = order[h], up_w[v] = w, order.push_back(v);
    vector<long long> size(n, 1), down(n, 0), answer(n, 0);
    for (int i = n - 1; i >= 1; --i) {
        int v = order[i], p = parent[v];
        size[p] += size[v];
        down[p] += down[v] + up_w[v] * size[v];
    }
    answer[0] = down[0];
    for (int i = 1; i < n; ++i) {
        int v = order[i];
        answer[v] = answer[parent[v]] + up_w[v] * (n - 2 * size[v]);
    }
    return answer;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Rerooting: one pass bottom-up gives subtree sizes and the distance sum from the root; moving the
// root from p to its child v changes every distance by +w for the n - size[v] nodes outside v's
// subtree and by -w for the size[v] inside.
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>) -> Vec<i64> {
    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
    for &(u, v, w) in &edges {
        adj[u].push((v, w));
        adj[v].push((u, w));
    }
    let mut parent = vec![0usize; n];
    let mut up_w = vec![0i64; n];
    let mut seen = vec![false; n];
    seen[0] = true;
    let mut order = vec![0usize];
    let mut h = 0;
    while h < order.len() {
        let u = order[h];
        h += 1;
        for &(v, w) in &adj[u] {
            if !seen[v] {
                seen[v] = true;
                parent[v] = u;
                up_w[v] = w;
                order.push(v);
            }
        }
    }
    let mut size = vec![1i64; n];
    let mut down = vec![0i64; n];
    for &v in order[1..].iter().rev() {
        let p = parent[v];
        size[p] += size[v];
        down[p] += down[v] + up_w[v] * size[v];
    }
    let mut answer = vec![0i64; n];
    answer[0] = down[0];
    for &v in &order[1..] {
        answer[v] = answer[parent[v]] + up_w[v] * (n as i64 - 2 * size[v]);
    }
    answer
}
```

</details>

#### What it costs
`O(n)` time and memory. The pattern is general: whenever the answer for a root can be updated in `O(1)` when the
root moves to a neighbour (sum of distances, farthest node, number of nodes within distance `k` for small `k`,
"how many edges point the wrong way"), the all-roots version costs the same as one root.

A related question: the node that **minimizes** the total (unweighted) distance is a **centroid**, a node whose
removal leaves no component bigger than `n / 2`. The answer array lets you check that directly.

#### Pitfalls
- A BFS from every node: `O(n²)`, 10 billion steps at `n = 100,000`.
- Recursion for the bottom-up pass on a deep tree.
- Using `n − size[c]` for both groups, or forgetting the factor `w` on weighted edges.
- `size` must be computed with the **same** root as the top-down pass.
