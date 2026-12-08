#### The idea
**Exchange lemma**: from a minimum spanning tree `T`, some strictly-second-best tree is `T + e − f` for one non-tree
edge `e` and one tree edge `f` on the cycle `e` closes. (Proof sketch: take a second-best tree `T'` that shares as
many edges with `T` as possible; if it differed in two or more edges, an exchange would give a tree in between that is
either cheaper than `T'` but still above `C`, or shares more edges.)

For a non-tree edge `e = (u, v, w)`, every tree edge `f` on the `u–v` path has `w(f) ≤ w` (else `T` would not be
minimum). The increase `w − w(f)` is smallest, and still **positive**, for

- `f` = the path maximum `m1`, when `m1 < w`;
- `f` = the largest path edge strictly below `m1`, when `m1 = w` (swapping out an edge of equal weight gives another
  minimum tree, which does not count).

```mermaid
flowchart LR
  n0((0)) -- "1" --- n1((1))
  n1 -- "2" --- n2((2))
  n2 -- "3" --- n3((3))
  n1 -. "add 1–3 (5): path max 3, so +2" .- n3
  n0 -. "add 0–2 (2): path max 2 = w, drop the 1 instead: +1" .- n2
```

In the example the tree costs 6. The edge `0–2` (cost 2) closes the cycle `0–1–2`, whose path edges cost `{1, 2}`.
Dropping the 2 gives another tree of cost 6, which does not count, so it drops the 1: `+1`. The edge `1–3` (cost 5)
closes `1–2–3` with maximum 3: `+2`. The answer is `6 + 1 = 7`.

To get the path values fast, binary lifting keeps for each jump the pair `(max, strict second max)` of edge weights,
and merging two jumps takes the top two distinct values of four.

#### A solution
```python
from collections import deque

NEG = float("-inf")


def top2(a1, a2, b1, b2):
    """Largest and strictly-second-largest of two (max, second) pairs."""
    m1 = a1 if a1 > b1 else b1
    m2 = a2 if a2 > b2 else b2
    if a1 != m1 and a1 > m2:
        m2 = a1
    if b1 != m1 and b1 > m2:
        m2 = b1
    return m1, m2


def solve(n, edges):
    uf = list(range(n))

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    order = sorted(range(len(edges)), key=lambda i: edges[i][2])
    in_tree = [False] * len(edges)
    adj = [[] for _ in range(n)]
    cost = taken = 0
    for i in order:
        u, v, w = edges[i]
        ru, rv = find(u), find(v)
        if ru != rv:
            uf[ru] = rv
            in_tree[i] = True
            adj[u].append((v, w))
            adj[v].append((u, w))
            cost += w
            taken += 1
    if taken != n - 1:
        return -1

    depth = [0] * n
    up0 = list(range(n))
    hi0, lo0 = [NEG] * n, [NEG] * n
    seen = [False] * n
    seen[0] = True
    queue = deque([0])
    while queue:
        u = queue.popleft()
        for v, w in adj[u]:
            if not seen[v]:
                seen[v] = True
                depth[v] = depth[u] + 1
                up0[v], hi0[v] = u, w
                queue.append(v)
    up, hi, lo = [up0], [hi0], [lo0]
    for _ in range(max(1, max(depth).bit_length()) - 1):
        pu, ph, pl = up[-1], hi[-1], lo[-1]
        nu, nh, nl = [0] * n, [0] * n, [0] * n
        for v in range(n):
            mid = pu[v]
            nu[v] = pu[mid]
            nh[v], nl[v] = top2(ph[v], pl[v], ph[mid], pl[mid])
        up.append(nu); hi.append(nh); lo.append(nl)
    levels = len(up)

    def path_top2(a, b):
        m1 = m2 = NEG
        if depth[a] < depth[b]:
            a, b = b, a
        diff, k = depth[a] - depth[b], 0
        while diff:
            if diff & 1:
                m1, m2 = top2(m1, m2, hi[k][a], lo[k][a])
                a = up[k][a]
            diff >>= 1
            k += 1
        if a != b:
            for k in range(levels - 1, -1, -1):
                if up[k][a] != up[k][b]:
                    m1, m2 = top2(m1, m2, hi[k][a], lo[k][a])
                    m1, m2 = top2(m1, m2, hi[k][b], lo[k][b])
                    a, b = up[k][a], up[k][b]
            m1, m2 = top2(m1, m2, hi0[a], lo0[a])
            m1, m2 = top2(m1, m2, hi0[b], lo0[b])
        return m1, m2

    best = None
    for i, (u, v, w) in enumerate(edges):
        if in_tree[i] or u == v:
            continue
        m1, m2 = path_top2(u, v)
        drop = m1 if m1 < w else m2
        if drop != NEG and (best is None or w - drop < best):
            best = w - drop
    return -1 if best is None else cost + best
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <climits>
#include <numeric>
#include <vector>
using namespace std;

const long long NEG = LLONG_MIN;

// Merge two (max, strictly smaller second max) pairs.
static pair<long long, long long> top2(long long a1, long long a2, long long b1, long long b2) {
    long long m1 = max(a1, b1), m2 = max(a2, b2);
    if (a1 != m1 && a1 > m2) m2 = a1;
    if (b1 != m1 && b1 > m2) m2 = b1;
    return {m1, m2};
}

// Kruskal's tree, then for every non-tree edge (u, v, w): swapping it for the heaviest tree edge on
// the u-v path that is strictly lighter than w gives the cheapest strictly worse tree through it.
// Binary lifting keeps the top two distinct weights on every 2^k jump.
long long solve(int n, vector<vector<int>>& edges) {
    int m = edges.size();
    vector<int> order(m), uf(n);
    iota(order.begin(), order.end(), 0);
    iota(uf.begin(), uf.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) { return edges[a][2] < edges[b][2]; });
    auto find = [&](int x) {
        while (uf[x] != x) x = uf[x] = uf[uf[x]];
        return x;
    };
    vector<char> in_tree(m, 0);
    vector<vector<pair<int, int>>> adj(n);
    long long cost = 0;
    int taken = 0;
    for (int i : order) {
        int u = edges[i][0], v = edges[i][1], ru = find(u), rv = find(v);
        if (ru == rv) continue;
        uf[ru] = rv;
        in_tree[i] = 1;
        adj[u].push_back({v, edges[i][2]});
        adj[v].push_back({u, edges[i][2]});
        cost += edges[i][2];
        ++taken;
    }
    if (taken != n - 1) return -1;
    int levels = 1;
    while ((1 << levels) < n) ++levels;
    vector<int> depth(n, 0), queue{0};
    vector<vector<int>> up(levels, vector<int>(n, 0));
    vector<vector<long long>> hi(levels, vector<long long>(n, NEG)), lo(levels, vector<long long>(n, NEG));
    vector<char> seen(n, 0);
    seen[0] = 1;
    for (size_t h = 0; h < queue.size(); ++h) {
        int u = queue[h];
        for (auto [v, w] : adj[u])
            if (!seen[v]) seen[v] = 1, depth[v] = depth[u] + 1, up[0][v] = u, hi[0][v] = w, queue.push_back(v);
    }
    for (int k = 1; k < levels; ++k)
        for (int v = 0; v < n; ++v) {
            int mid = up[k - 1][v];
            up[k][v] = up[k - 1][mid];
            tie(hi[k][v], lo[k][v]) = top2(hi[k - 1][v], lo[k - 1][v], hi[k - 1][mid], lo[k - 1][mid]);
        }
    auto path_top2 = [&](int a, int b) {
        long long m1 = NEG, m2 = NEG;
        if (depth[a] < depth[b]) swap(a, b);
        for (int diff = depth[a] - depth[b], k = 0; diff; diff >>= 1, ++k)
            if (diff & 1) tie(m1, m2) = top2(m1, m2, hi[k][a], lo[k][a]), a = up[k][a];
        if (a != b) {
            for (int k = levels - 1; k >= 0; --k)
                if (up[k][a] != up[k][b]) {
                    tie(m1, m2) = top2(m1, m2, hi[k][a], lo[k][a]);
                    tie(m1, m2) = top2(m1, m2, hi[k][b], lo[k][b]);
                    a = up[k][a], b = up[k][b];
                }
            tie(m1, m2) = top2(m1, m2, hi[0][a], lo[0][a]);
            tie(m1, m2) = top2(m1, m2, hi[0][b], lo[0][b]);
        }
        return make_pair(m1, m2);
    };
    bool found = false;
    long long best = 0;
    for (int i = 0; i < m; ++i) {
        int u = edges[i][0], v = edges[i][1];
        long long w = edges[i][2];
        if (in_tree[i] || u == v) continue;
        auto [m1, m2] = path_top2(u, v);
        long long drop = m1 < w ? m1 : m2;
        if (drop != NEG && (!found || w - drop < best)) best = w - drop, found = true;
    }
    return found ? cost + best : -1;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
const NEG: i64 = i64::MIN;

// Merge two (max, strictly smaller second max) pairs.
fn top2(a1: i64, a2: i64, b1: i64, b2: i64) -> (i64, i64) {
    let m1 = a1.max(b1);
    let mut m2 = a2.max(b2);
    if a1 != m1 && a1 > m2 {
        m2 = a1;
    }
    if b1 != m1 && b1 > m2 {
        m2 = b1;
    }
    (m1, m2)
}

fn find(uf: &mut Vec<usize>, mut x: usize) -> usize {
    while uf[x] != x {
        uf[x] = uf[uf[x]];
        x = uf[x];
    }
    x
}

// Kruskal's tree, then for every non-tree edge (u, v, w): swapping it for the heaviest tree edge on
// the u-v path that is strictly lighter than w gives the cheapest strictly worse tree through it.
// Binary lifting keeps the top two distinct weights on every 2^k jump.
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>) -> i64 {
    let m = edges.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by_key(|&i| edges[i].2);
    let mut uf: Vec<usize> = (0..n).collect();
    let mut in_tree = vec![false; m];
    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
    let (mut cost, mut taken) = (0i64, 0usize);
    for &i in &order {
        let (u, v, w) = edges[i];
        let (ru, rv) = (find(&mut uf, u), find(&mut uf, v));
        if ru == rv {
            continue;
        }
        uf[ru] = rv;
        in_tree[i] = true;
        adj[u].push((v, w));
        adj[v].push((u, w));
        cost += w;
        taken += 1;
    }
    if taken != n - 1 {
        return -1;
    }
    let mut levels = 1;
    while (1 << levels) < n {
        levels += 1;
    }
    let mut depth = vec![0usize; n];
    let mut up = vec![vec![0usize; n]; levels];
    let mut hi = vec![vec![NEG; n]; levels];
    let mut lo = vec![vec![NEG; n]; levels];
    let mut seen = vec![false; n];
    seen[0] = true;
    let mut queue = vec![0usize];
    let mut h = 0;
    while h < queue.len() {
        let u = queue[h];
        h += 1;
        for &(v, w) in &adj[u] {
            if !seen[v] {
                seen[v] = true;
                depth[v] = depth[u] + 1;
                up[0][v] = u;
                hi[0][v] = w;
                queue.push(v);
            }
        }
    }
    for k in 1..levels {
        for v in 0..n {
            let mid = up[k - 1][v];
            up[k][v] = up[k - 1][mid];
            let (a, b) = top2(hi[k - 1][v], lo[k - 1][v], hi[k - 1][mid], lo[k - 1][mid]);
            hi[k][v] = a;
            lo[k][v] = b;
        }
    }
    let path_top2 = |a: usize, b: usize| -> (i64, i64) {
        let (mut m1, mut m2) = (NEG, NEG);
        let (mut a, mut b) = if depth[a] < depth[b] { (b, a) } else { (a, b) };
        let (mut diff, mut k) = (depth[a] - depth[b], 0);
        while diff > 0 {
            if diff & 1 == 1 {
                let t = top2(m1, m2, hi[k][a], lo[k][a]);
                m1 = t.0;
                m2 = t.1;
                a = up[k][a];
            }
            diff >>= 1;
            k += 1;
        }
        if a != b {
            for k in (0..levels).rev() {
                if up[k][a] != up[k][b] {
                    let t = top2(m1, m2, hi[k][a], lo[k][a]);
                    let t = top2(t.0, t.1, hi[k][b], lo[k][b]);
                    m1 = t.0;
                    m2 = t.1;
                    a = up[k][a];
                    b = up[k][b];
                }
            }
            let t = top2(m1, m2, hi[0][a], lo[0][a]);
            let t = top2(t.0, t.1, hi[0][b], lo[0][b]);
            m1 = t.0;
            m2 = t.1;
        }
        (m1, m2)
    };
    let mut best: Option<i64> = None;
    for i in 0..m {
        let (u, v, w) = edges[i];
        if in_tree[i] || u == v {
            continue;
        }
        let (m1, m2) = path_top2(u, v);
        let drop = if m1 < w { m1 } else { m2 };
        if drop != NEG && best.map_or(true, |b| w - drop < b) {
            best = Some(w - drop);
        }
    }
    best.map_or(-1, |b| cost + b)
}
```

</details>

#### What it costs
`O(m log m)` for Kruskal, `O(n log n)` for the tables and `O(log n)` per non-tree edge. With small `n`, a simpler
`O(n²)` method precomputes the path maximum between every pair with one DFS per root.

The non-strict version (any second tree, possibly equal cost) only needs the path maximum. The same machinery answers
"what does the MST cost if edge `e` must be used" (add `e`, drop the path maximum) and "how much can a tree edge's cost
rise before it leaves the MST" (the cheapest non-tree edge whose cycle covers it).

#### Pitfalls
- Dropping the path maximum when it **equals** `w`: that gives another minimum tree, not a strictly larger one.
- A second maximum that is not strict (`m2 == m1` when two path edges tie): the merge must skip equal values.
- Including self-loops as candidates: they close no useful cycle.
- Answering for a disconnected graph instead of returning `-1`.
