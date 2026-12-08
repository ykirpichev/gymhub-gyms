#### The idea
**Cycle property**: on any cycle, a narrowest link (bandwidth strictly below the others) is not needed by any widest
route, because the rest of the cycle offers a detour that is at least as wide. Removing such links until no cycle is
left yields a **maximum spanning forest**, and every widest-route value is preserved on it. On a tree there is only
one route, so a query is "the minimum edge on the tree path", which binary lifting answers with an extra table:

- `up[k][v]`: the `2^k`-th ancestor of `v`,
- `low[k][v]`: the narrowest link on those `2^k` steps, with `low[k][v] = min(low[k−1][v], low[k−1][up[k−1][v]])`.

```mermaid
flowchart LR
  n0((0)) -- "7" --- n2((2))
  n2 -- "5" --- n3((3))
  n3 -- "9" --- n1((1))
  n0 -. "4 (not in forest)" .- n1
  n1 -. "2 (not in forest)" .- n2
  n4((4))
```

The example's maximum spanning forest: links 9, 7 and 5 in one tree, host 4 alone. Query `0 → 3` walks `0–2–3`:
`min(7, 5) = 5`. Query `1 → 2` walks `1–3–2`: `min(9, 5) = 5`.

#### A solution
```python
from collections import deque


def solve(n, links, queries):
    parent_uf = list(range(n))

    def find(x):
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    adj = [[] for _ in range(n)]
    for u, v, b in sorted(links, key=lambda e: -e[2]):    # Kruskal, widest first
        ru, rv = find(u), find(v)
        if ru != rv:
            parent_uf[ru] = rv
            adj[u].append((v, b))
            adj[v].append((u, b))

    comp = [-1] * n
    depth = [0] * n
    up0 = list(range(n))
    low0 = [float("inf")] * n
    for root in range(n):                                  # BFS each tree of the forest
        if comp[root] != -1:
            continue
        comp[root] = root
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for v, b in adj[u]:
                if comp[v] == -1:
                    comp[v] = root
                    depth[v] = depth[u] + 1
                    up0[v], low0[v] = u, b
                    queue.append(v)

    up, low = [up0], [low0]
    for _ in range(max(1, max(depth).bit_length()) - 1):
        pu, pl = up[-1], low[-1]
        up.append([pu[pu[v]] for v in range(n)])
        low.append([min(pl[v], pl[pu[v]]) for v in range(n)])
    levels = len(up)

    answers = []
    for a, b in queries:
        if comp[a] != comp[b]:
            answers.append(-1)
            continue
        best = float("inf")
        if depth[a] < depth[b]:
            a, b = b, a
        diff, k = depth[a] - depth[b], 0
        while diff:
            if diff & 1:
                best = min(best, low[k][a])
                a = up[k][a]
            diff >>= 1
            k += 1
        if a != b:
            for k in range(levels - 1, -1, -1):
                if up[k][a] != up[k][b]:
                    best = min(best, low[k][a], low[k][b])
                    a, b = up[k][a], up[k][b]
            best = min(best, low0[a], low0[b])
        answers.append(best)
    return answers
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <climits>
#include <numeric>
#include <vector>
using namespace std;

// The widest route between two hosts runs along the maximum spanning forest (cycle property).
// Build it with Kruskal from the widest link down, then answer each query with binary lifting
// that carries the narrowest link on every 2^k jump.
vector<long long> solve(int n, vector<vector<int>>& links, vector<vector<int>>& queries) {
    vector<int> order(links.size()), uf(n);
    iota(order.begin(), order.end(), 0);
    iota(uf.begin(), uf.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) { return links[a][2] > links[b][2]; });
    auto find = [&](int x) {
        while (uf[x] != x) x = uf[x] = uf[uf[x]];
        return x;
    };
    vector<vector<pair<int, int>>> adj(n);
    for (int e : order) {
        int u = links[e][0], v = links[e][1], ru = find(u), rv = find(v);
        if (ru != rv) uf[ru] = rv, adj[u].push_back({v, links[e][2]}), adj[v].push_back({u, links[e][2]});
    }
    vector<int> comp(n, -1), depth(n, 0), up0(n);
    vector<long long> low0(n, LLONG_MAX);
    iota(up0.begin(), up0.end(), 0);
    for (int root = 0; root < n; ++root) {
        if (comp[root] != -1) continue;
        comp[root] = root;
        vector<int> queue{root};
        for (size_t h = 0; h < queue.size(); ++h) {
            int u = queue[h];
            for (auto [v, b] : adj[u])
                if (comp[v] == -1) comp[v] = root, depth[v] = depth[u] + 1, up0[v] = u, low0[v] = b, queue.push_back(v);
        }
    }
    int levels = 1;
    while ((1 << levels) < n) ++levels;
    vector<vector<int>> up{up0};
    vector<vector<long long>> low{low0};
    for (int k = 1; k < levels; ++k) {
        vector<int> nu(n);
        vector<long long> nl(n);
        for (int v = 0; v < n; ++v) nu[v] = up[k - 1][up[k - 1][v]], nl[v] = min(low[k - 1][v], low[k - 1][up[k - 1][v]]);
        up.push_back(nu);
        low.push_back(nl);
    }
    vector<long long> answers;
    for (auto& q : queries) {
        int a = q[0], b = q[1];
        if (comp[a] != comp[b]) {
            answers.push_back(-1);
            continue;
        }
        long long best = LLONG_MAX;
        if (depth[a] < depth[b]) swap(a, b);
        for (int diff = depth[a] - depth[b], k = 0; diff; diff >>= 1, ++k)
            if (diff & 1) best = min(best, low[k][a]), a = up[k][a];
        if (a != b) {
            for (int k = levels - 1; k >= 0; --k)
                if (up[k][a] != up[k][b]) best = min({best, low[k][a], low[k][b]}), a = up[k][a], b = up[k][b];
            best = min({best, low0[a], low0[b]});
        }
        answers.push_back(best);
    }
    return answers;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
fn find(uf: &mut Vec<usize>, mut x: usize) -> usize {
    while uf[x] != x {
        uf[x] = uf[uf[x]];
        x = uf[x];
    }
    x
}

// The widest route between two hosts runs along the maximum spanning forest (cycle property).
// Build it with Kruskal from the widest link down, then answer each query with binary lifting
// that carries the narrowest link on every 2^k jump.
pub fn solve(n: usize, links: Vec<(usize, usize, i64)>, queries: Vec<(usize, usize)>) -> Vec<i64> {
    let mut sorted = links;
    sorted.sort_by(|a, b| b.2.cmp(&a.2));
    let mut uf: Vec<usize> = (0..n).collect();
    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n];
    for &(u, v, b) in &sorted {
        let (ru, rv) = (find(&mut uf, u), find(&mut uf, v));
        if ru != rv {
            uf[ru] = rv;
            adj[u].push((v, b));
            adj[v].push((u, b));
        }
    }
    const NONE: usize = usize::MAX;
    let mut comp = vec![NONE; n];
    let mut depth = vec![0usize; n];
    let mut up0: Vec<usize> = (0..n).collect();
    let mut low0 = vec![i64::MAX; n];
    for root in 0..n {
        if comp[root] != NONE {
            continue;
        }
        comp[root] = root;
        let mut queue = vec![root];
        let mut h = 0;
        while h < queue.len() {
            let u = queue[h];
            h += 1;
            for &(v, b) in &adj[u] {
                if comp[v] == NONE {
                    comp[v] = root;
                    depth[v] = depth[u] + 1;
                    up0[v] = u;
                    low0[v] = b;
                    queue.push(v);
                }
            }
        }
    }
    let mut levels = 1;
    while (1 << levels) < n {
        levels += 1;
    }
    let mut up = vec![up0.clone()];
    let mut low = vec![low0.clone()];
    for k in 1..levels {
        let nu: Vec<usize> = (0..n).map(|v| up[k - 1][up[k - 1][v]]).collect();
        let nl: Vec<i64> = (0..n).map(|v| low[k - 1][v].min(low[k - 1][up[k - 1][v]])).collect();
        up.push(nu);
        low.push(nl);
    }
    queries
        .iter()
        .map(|&(a, b)| {
            if comp[a] != comp[b] {
                return -1;
            }
            let mut best = i64::MAX;
            let (mut a, mut b) = if depth[a] < depth[b] { (b, a) } else { (a, b) };
            let (mut diff, mut k) = (depth[a] - depth[b], 0);
            while diff > 0 {
                if diff & 1 == 1 {
                    best = best.min(low[k][a]);
                    a = up[k][a];
                }
                diff >>= 1;
                k += 1;
            }
            if a != b {
                for k in (0..levels).rev() {
                    if up[k][a] != up[k][b] {
                        best = best.min(low[k][a]).min(low[k][b]);
                        a = up[k][a];
                        b = up[k][b];
                    }
                }
                best = best.min(low0[a]).min(low0[b]);
            }
            best
        })
        .collect()
}
```

</details>

#### What it costs
`O(m log m)` for the sort, `O(n log n)` for the tables, `O(log n)` per query. Two offline alternatives:

- **Kruskal reconstruction tree**: when Kruskal merges two components with a link of bandwidth `b`, create a new node
  with value `b` whose children are the two component roots. The answer for `a, b` is the value of their LCA.
- **Sorting queries**: process links from widest to narrowest; the answer to a query is the bandwidth of the link that
  first puts its two hosts in one component (with small-to-large merging of query sets, or parallel binary search).

The same structure with a **minimum** spanning tree answers "the smallest possible maximum edge" (minimax paths), for
example the lowest water level at which two points become connected.

#### Pitfalls
- Running a modified Dijkstra per query: correct (widest path is a Dijkstra variant) but `O(m log n)` per query.
- Taking the minimum only on the deeper node's side, or forgetting the last two edges into the LCA (`low0[a]` and
  `low0[b]`).
- Treating hosts in different trees as connected because the BFS gave both depth 0: compare components first.
- Recursion during the forest traversal.
