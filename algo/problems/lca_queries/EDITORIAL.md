#### The idea
**Binary lifting** stores, for every node, its ancestors at distances 1, 2, 4, 8, …: `up[k][v]` is the `2^k`-th
ancestor. Any upward walk of length `d` is then at most `log₂ d` jumps, one per set bit of `d`. The table builds
itself from the previous level: the `2^k`-th ancestor is the `2^(k−1)`-th ancestor of the `2^(k−1)`-th ancestor.

<figure class="diagram">
<svg viewBox="0 0 560 150" width="560" role="img" aria-label="A chain of nodes with jump pointers of length 1, 2 and 4">
<g class="d-line">
<line x1="40" y1="110" x2="520" y2="110"/>
</g>
<circle cx="40" cy="110" r="13" class="d-b"/><circle cx="100" cy="110" r="13" class="d-box"/><circle cx="160" cy="110" r="13" class="d-box"/>
<circle cx="220" cy="110" r="13" class="d-box"/><circle cx="280" cy="110" r="13" class="d-box"/><circle cx="340" cy="110" r="13" class="d-box"/>
<circle cx="400" cy="110" r="13" class="d-box"/><circle cx="460" cy="110" r="13" class="d-box"/><circle cx="520" cy="110" r="13" class="d-a"/>
<text x="40" y="115" class="d-text" text-anchor="middle">r</text><text x="520" y="115" class="d-text" text-anchor="middle">v</text>
<path d="M520 96 Q490 70 460 96" class="d-line"/><text x="490" y="72" class="d-muted" text-anchor="middle">up[0]</text>
<path d="M520 96 Q460 50 400 96" class="d-line"/><text x="460" y="52" class="d-muted" text-anchor="middle">up[1]</text>
<path d="M520 96 Q400 15 280 96" class="d-line"/><text x="400" y="30" class="d-muted" text-anchor="middle">up[2]</text>
<text x="40" y="145" class="d-muted" text-anchor="middle">root</text>
<text x="280" y="145" class="d-muted" text-anchor="middle">lift by 6 = 4 + 2: up[2] then up[1]</text>
</svg>
<figcaption>Jumps of 1, 2 and 4 from v. Lifting by any distance d uses one jump per set bit of d.</figcaption>
</figure>

A query `lca(a, b)`:

1. Lift the deeper node by the depth difference. If the nodes are now equal, that node is the LCA (one was an
   ancestor of the other).
2. For `k` from high to low: if `up[k][a] ≠ up[k][b]`, jump both. Jumps that would land on a common ancestor are
   skipped, so the nodes stop exactly one step below the LCA.
3. Return `up[0][a]`.

#### A solution
```python
from collections import deque


def solve(parent, queries):
    n = len(parent)
    root = parent.index(-1)
    children = [[] for _ in range(n)]
    for v, p in enumerate(parent):
        if p != -1:
            children[p].append(v)
    depth = [0] * n
    queue = deque([root])
    while queue:                                   # BFS for depths: no recursion on deep trees
        u = queue.popleft()
        for c in children[u]:
            depth[c] = depth[u] + 1
            queue.append(c)

    up = [[root if p == -1 else p for p in parent]]
    for _ in range(max(1, max(depth).bit_length()) - 1):
        prev = up[-1]
        up.append([prev[p] for p in prev])         # 2^k-th ancestor = (2^(k-1))-th of the (2^(k-1))-th
    levels = len(up)

    answers = []
    for a, b in queries:
        if depth[a] < depth[b]:
            a, b = b, a
        diff, k = depth[a] - depth[b], 0
        while diff:
            if diff & 1:
                a = up[k][a]
            diff >>= 1
            k += 1
        if a != b:
            for k in range(levels - 1, -1, -1):
                row = up[k]
                if row[a] != row[b]:
                    a, b = row[a], row[b]
            a = up[0][a]
        answers.append(a)
    return answers
```

<details><summary>The same in C++</summary>

```cpp
#include <vector>
using namespace std;

// Binary lifting: up[k][v] is the 2^k-th ancestor of v. Lift the deeper node to the same depth,
// then lift both while their ancestors differ; the parent of where they stop is the LCA.
vector<int> solve(vector<int>& parent, vector<vector<int>>& queries) {
    int n = parent.size(), root = 0;
    vector<vector<int>> children(n);
    for (int v = 0; v < n; ++v) {
        if (parent[v] == -1) root = v;
        else children[parent[v]].push_back(v);
    }
    vector<int> depth(n, 0), order{root};
    for (size_t h = 0; h < order.size(); ++h)
        for (int c : children[order[h]]) depth[c] = depth[order[h]] + 1, order.push_back(c);
    int levels = 1;
    while ((1 << levels) < n) ++levels;
    vector<vector<int>> up(levels, vector<int>(n));
    for (int v = 0; v < n; ++v) up[0][v] = parent[v] == -1 ? root : parent[v];
    for (int k = 1; k < levels; ++k)
        for (int v = 0; v < n; ++v) up[k][v] = up[k - 1][up[k - 1][v]];
    vector<int> answers;
    answers.reserve(queries.size());
    for (auto& q : queries) {
        int a = q[0], b = q[1];
        if (depth[a] < depth[b]) swap(a, b);
        for (int diff = depth[a] - depth[b], k = 0; diff; diff >>= 1, ++k)
            if (diff & 1) a = up[k][a];
        if (a != b) {
            for (int k = levels - 1; k >= 0; --k)
                if (up[k][a] != up[k][b]) a = up[k][a], b = up[k][b];
            a = up[0][a];
        }
        answers.push_back(a);
    }
    return answers;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Binary lifting: up[k][v] is the 2^k-th ancestor of v. Lift the deeper node to the same depth,
// then lift both while their ancestors differ; the parent of where they stop is the LCA.
pub fn solve(parent: Vec<i64>, queries: Vec<(usize, usize)>) -> Vec<usize> {
    let n = parent.len();
    let root = parent.iter().position(|&p| p == -1).unwrap();
    let mut children = vec![Vec::new(); n];
    for v in 0..n {
        if parent[v] >= 0 {
            children[parent[v] as usize].push(v);
        }
    }
    let mut depth = vec![0usize; n];
    let mut order = vec![root];
    let mut h = 0;
    while h < order.len() {
        let u = order[h];
        h += 1;
        for &c in &children[u] {
            depth[c] = depth[u] + 1;
            order.push(c);
        }
    }
    let mut levels = 1;
    while (1 << levels) < n {
        levels += 1;
    }
    let mut up = vec![(0..n).map(|v| if parent[v] < 0 { root } else { parent[v] as usize }).collect::<Vec<_>>()];
    for k in 1..levels {
        let next: Vec<usize> = (0..n).map(|v| up[k - 1][up[k - 1][v]]).collect();
        up.push(next);
    }
    queries
        .iter()
        .map(|&(a, b)| {
            let (mut a, mut b) = if depth[a] < depth[b] { (b, a) } else { (a, b) };
            let (mut diff, mut k) = (depth[a] - depth[b], 0);
            while diff > 0 {
                if diff & 1 == 1 {
                    a = up[k][a];
                }
                diff >>= 1;
                k += 1;
            }
            if a != b {
                for k in (0..levels).rev() {
                    if up[k][a] != up[k][b] {
                        a = up[k][a];
                        b = up[k][b];
                    }
                }
                a = up[0][a];
            }
            a
        })
        .collect()
}
```

</details>

#### What it costs
`O(n log n)` time and memory to build, `O(log n)` per query. Alternatives:

- **Euler tour + sparse table**: record nodes in DFS order with depths; the LCA is the shallowest node between the two
  first occurrences. `O(n log n)` build, `O(1)` per query (see the sparse table exercise).
- **Tarjan's offline LCA**: union-find during one DFS, nearly linear when all queries are known up front.
- Binary lifting does more than LCA: the `k`-th ancestor, and, if each jump also stores the min/max/sum of the edges
  it skips, path aggregates. The next two exercises use exactly that.

#### Pitfalls
- Recursion to compute depths on a chain of 100,000 checkpoints.
- Assuming node 0 is the root, or that parents have smaller numbers than children.
- Letting the root point to `-1` in `up[0]`: `prev[-1]` silently reads the **last** element of the list in Python.
  Point the root at itself.
- In step 2, iterating `k` from low to high: the greedy only works from the largest jump down.
