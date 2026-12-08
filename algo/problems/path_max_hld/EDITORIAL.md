#### The idea
The light-edge bound is what makes it work: crossing a light edge from parent to child, the subtree at least halves,
so any path crosses `O(log n)` light edges and `O(log n)` chains, each a segment-tree range: `O(log² n)` per query,
`O(log n)` per update. The same layout supports path sums, path assignments (with lazy propagation) and subtree
queries (a subtree is also one contiguous block in this order).

```mermaid
flowchart TB
    R["0"] ==>|heavy| A["1"]
    R -->|light| B["2"]
    A ==>|heavy| C["3"]
    A -->|light| D["4"]
    B ==>|heavy| E["5"]
```

#### A solution
```python
def solve(n, edges, values, queries):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    parent, depth, order = [-1] * n, [0] * n, [0]
    for u in order:                          # BFS order from the root 0
        for v in adj[u]:
            if v != parent[u]:
                parent[v], depth[v] = u, depth[u] + 1
                order.append(v)
    size, heavy = [1] * n, [-1] * n
    for u in reversed(order):
        p = parent[u]
        if p >= 0:
            size[p] += size[u]
            if heavy[p] < 0 or size[u] > size[heavy[p]]:
                heavy[p] = u
    head, pos = [0] * n, [0] * n
    nxt, stack = 0, [0]
    while stack:                             # every chain gets consecutive positions
        top = stack.pop()
        v = top
        while v >= 0:
            head[v], pos[v] = top, nxt
            nxt += 1
            for w in adj[v]:
                if w != parent[v] and w != heavy[v]:
                    stack.append(w)
            v = heavy[v]
    seg = [float("-inf")] * (2 * n)          # iterative max segment tree over positions
    for v in range(n):
        seg[n + pos[v]] = values[v]
    for i in range(n - 1, 0, -1):
        seg[i] = max(seg[2 * i], seg[2 * i + 1])

    def range_max(lo, hi):                   # inclusive positions
        best = float("-inf")
        lo += n
        hi += n + 1
        while lo < hi:
            if lo & 1:
                best = max(best, seg[lo]); lo += 1
            if hi & 1:
                hi -= 1; best = max(best, seg[hi])
            lo >>= 1
            hi >>= 1
        return best

    out = []
    for kind, a, b in queries:
        if kind == 0:                        # set the value of node a to b
            i = pos[a] + n
            seg[i] = b
            i >>= 1
            while i:
                seg[i] = max(seg[2 * i], seg[2 * i + 1])
                i >>= 1
            continue
        best = float("-inf")
        while head[a] != head[b]:            # lift the endpoint whose chain head is deeper
            if depth[head[a]] < depth[head[b]]:
                a, b = b, a
            best = max(best, range_max(pos[head[a]], pos[a]))
            a = parent[head[a]]
        if depth[a] > depth[b]:
            a, b = b, a
        out.append(max(best, range_max(pos[a], pos[b])))
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <climits>
#include <vector>
using namespace std;

// Heavy-light decomposition with an iterative max segment tree over chain positions.
vector<long long> solve(int n, vector<vector<int>>& edges, vector<long long>& values, vector<vector<long long>>& queries) {
    vector<vector<int>> adj(n);
    for (auto& e : edges) adj[e[0]].push_back(e[1]), adj[e[1]].push_back(e[0]);
    vector<int> parent(n, -1), depth(n, 0), order = {0}, size(n, 1), heavy(n, -1), head(n), pos(n);
    for (size_t i = 0; i < order.size(); ++i) {
        int u = order[i];
        for (int v : adj[u])
            if (v != parent[u]) parent[v] = u, depth[v] = depth[u] + 1, order.push_back(v);
    }
    for (int i = n - 1; i > 0; --i) {
        int u = order[i], p = parent[u];
        size[p] += size[u];
        if (heavy[p] < 0 || size[u] > size[heavy[p]]) heavy[p] = u;
    }
    int next = 0;
    vector<int> stack = {0};
    while (!stack.empty()) {
        int top = stack.back();
        stack.pop_back();
        for (int v = top; v >= 0; v = heavy[v]) {
            head[v] = top, pos[v] = next++;
            for (int w : adj[v])
                if (w != parent[v] && w != heavy[v]) stack.push_back(w);
        }
    }
    vector<long long> seg(2 * n, LLONG_MIN);
    for (int v = 0; v < n; ++v) seg[n + pos[v]] = values[v];
    for (int i = n - 1; i > 0; --i) seg[i] = max(seg[2 * i], seg[2 * i + 1]);
    auto range_max = [&](int lo, int hi) {
        long long best = LLONG_MIN;
        for (lo += n, hi += n + 1; lo < hi; lo >>= 1, hi >>= 1) {
            if (lo & 1) best = max(best, seg[lo++]);
            if (hi & 1) best = max(best, seg[--hi]);
        }
        return best;
    };
    vector<long long> out;
    for (auto& q : queries) {
        int a = q[1];
        if (q[0] == 0) {
            int i = pos[a] + n;
            for (seg[i] = q[2], i >>= 1; i; i >>= 1) seg[i] = max(seg[2 * i], seg[2 * i + 1]);
            continue;
        }
        int b = q[2];
        long long best = LLONG_MIN;
        while (head[a] != head[b]) {
            if (depth[head[a]] < depth[head[b]]) swap(a, b);
            best = max(best, range_max(pos[head[a]], pos[a]));
            a = parent[head[a]];
        }
        if (depth[a] > depth[b]) swap(a, b);
        out.push_back(max(best, range_max(pos[a], pos[b])));
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Heavy-light decomposition with an iterative max segment tree over chain positions.
pub fn solve(n: usize, edges: Vec<(usize, usize)>, values: Vec<i64>, queries: Vec<Vec<i64>>) -> Vec<i64> {
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in &edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    const NONE: usize = usize::MAX;
    let mut parent = vec![NONE; n];
    let mut depth = vec![0usize; n];
    let mut order = vec![0usize];
    let mut i = 0;
    while i < order.len() {
        let u = order[i];
        for &v in &adj[u] {
            if v != parent[u] {
                parent[v] = u;
                depth[v] = depth[u] + 1;
                order.push(v);
            }
        }
        i += 1;
    }
    let mut size = vec![1usize; n];
    let mut heavy = vec![NONE; n];
    for &u in order.iter().skip(1).rev() {
        let p = parent[u];
        size[p] += size[u];
        if heavy[p] == NONE || size[u] > size[heavy[p]] {
            heavy[p] = u;
        }
    }
    let mut head = vec![0usize; n];
    let mut pos = vec![0usize; n];
    let mut next = 0;
    let mut stack = vec![0usize];
    while let Some(top) = stack.pop() {
        let mut v = top;
        while v != NONE {
            head[v] = top;
            pos[v] = next;
            next += 1;
            for &w in &adj[v] {
                if w != parent[v] && w != heavy[v] {
                    stack.push(w);
                }
            }
            v = heavy[v];
        }
    }
    let mut seg = vec![i64::MIN; 2 * n];
    for v in 0..n {
        seg[n + pos[v]] = values[v];
    }
    for i in (1..n).rev() {
        seg[i] = seg[2 * i].max(seg[2 * i + 1]);
    }
    let range_max = |seg: &Vec<i64>, lo: usize, hi: usize| {
        let (mut lo, mut hi, mut best) = (lo + n, hi + n + 1, i64::MIN);
        while lo < hi {
            if lo & 1 == 1 {
                best = best.max(seg[lo]);
                lo += 1;
            }
            if hi & 1 == 1 {
                hi -= 1;
                best = best.max(seg[hi]);
            }
            lo >>= 1;
            hi >>= 1;
        }
        best
    };
    let mut out = Vec::new();
    for q in &queries {
        let mut a = q[1] as usize;
        if q[0] == 0 {
            let mut i = pos[a] + n;
            seg[i] = q[2];
            i >>= 1;
            while i > 0 {
                seg[i] = seg[2 * i].max(seg[2 * i + 1]);
                i >>= 1;
            }
            continue;
        }
        let mut b = q[2] as usize;
        let mut best = i64::MIN;
        while head[a] != head[b] {
            if depth[head[a]] < depth[head[b]] {
                std::mem::swap(&mut a, &mut b);
            }
            best = best.max(range_max(&seg, pos[head[a]], pos[a]));
            a = parent[head[a]];
        }
        if depth[a] > depth[b] {
            std::mem::swap(&mut a, &mut b);
        }
        out.push(best.max(range_max(&seg, pos[a], pos[b])));
    }
    out
}
```

</details>

#### What it costs
`O(n)` to decompose, `O(log² n)` per path query and `O(log n)` per update, `O(n)` memory. Link-cut trees handle a
changing tree shape at `O(log n)` amortised; for a static tree without updates, binary lifting stores path maxima
directly (see "Widest route between hosts").

#### Pitfalls
- Recursing to compute sizes on a 50,000-node chain: Python's recursion limit. Use an explicit order.
- Laying out chains so a heavy child does not follow its parent: ranges stop being contiguous.
- Lifting the endpoint with the deeper node instead of the deeper chain head.
- Starting the maximum at `0` when temperatures can be negative.
