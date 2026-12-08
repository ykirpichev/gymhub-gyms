#### The idea
Every DFS of an undirected graph splits the edges into **tree edges** and **back edges**, and a back edge always joins a
node to one of its ancestors. A subtree can therefore only "escape upwards" through back edges, and `low[u]` records
how high the subtree of `u` can escape: the smallest discovery index reachable by going down tree edges and then up one
back edge.

```mermaid
flowchart TB
  n0(("0 · idx 0")) --> n1(("1 · idx 1"))
  n1 --> n2(("2 · idx 2"))
  n2 -. back edge .-> n0
  n1 --> n3(("3 · idx 3"))
  n3 --> n4(("4 · idx 4"))
  n4 --> n5(("5 · idx 5"))
  n5 -. back edge .-> n3
  n5 --> n6(("6 · idx 6"))
  n6 -. "second 5–6 cable" .-> n5
```

With the example's DFS above: `low[2] = 0`, `low[3] = low[4] = low[5] = 3`, `low[6] = 5`.

- **Bridge** `p – c` (tree edge) iff `low[c] > index[p]`: the subtree of `c` cannot reach `p` or above without this
  edge. Here `1 – 3` (`low[3] = 3 > 1`). `5 – 6` is not, because the second cable gives `low[6] = 5`.
- **Cut vertex**, non-root `p`: some child `c` has `low[c] >= index[p]`: that child's subtree cannot get around `p`.
  Here `1` (child 3), `3` (child 4) and `5` (child 6: `low = 5 >= 5`).
- **Cut vertex**, root: at least two tree children (in a DFS, separate root subtrees have no edge between them).

#### A solution
```python
def solve(n, edges):
    adj = [[] for _ in range(n)]
    for eid, (u, v) in enumerate(edges):
        if u != v:                              # a self-loop never matters
            adj[u].append((v, eid))
            adj[v].append((u, eid))
    index = [-1] * n
    low = [0] * n
    pos = [0] * n
    bridges, cuts, counter = [], set(), 0
    for root in range(n):
        if index[root] != -1:
            continue
        index[root] = low[root] = counter
        counter += 1
        root_children = 0
        frames = [(root, -1)]                   # (node, id of the edge we came in by)
        while frames:
            u, in_edge = frames[-1]
            if pos[u] < len(adj[u]):
                v, eid = adj[u][pos[u]]
                pos[u] += 1
                if eid == in_edge:
                    continue                    # skip the cable we arrived on, not every cable to the parent
                if index[v] == -1:
                    index[v] = low[v] = counter
                    counter += 1
                    frames.append((v, eid))
                    if u == root:
                        root_children += 1
                elif index[v] < low[u]:
                    low[u] = index[v]           # back edge
            else:
                frames.pop()
                if frames:
                    p = frames[-1][0]
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > index[p]:
                        bridges.append([min(p, u), max(p, u)])
                    if p != root and low[u] >= index[p]:
                        cuts.add(p)
        if root_children >= 2:
            cuts.add(root)
    bridges.sort()
    return {"bridges": bridges, "cut_vertices": sorted(cuts)}
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <utility>
#include <vector>
using namespace std;

struct Result {
    vector<pair<int, int>> bridges;
    vector<int> cut_vertices;
};

// Iterative DFS with low-links over edge ids (so parallel cables are not mistaken for the tree
// edge). Child u of p: low[u] > index[p] makes (p, u) a bridge; low[u] >= index[p] makes p a cut
// vertex, except the root, which is one when it has two or more DFS children.
Result solve(int n, vector<vector<int>>& edges) {
    vector<vector<pair<int, int>>> adj(n);
    for (int e = 0; e < (int)edges.size(); ++e) {
        int u = edges[e][0], v = edges[e][1];
        if (u != v) adj[u].push_back({v, e}), adj[v].push_back({u, e});
    }
    vector<int> index(n, -1), low(n), pos(n, 0);
    vector<char> cut(n, 0);
    Result result;
    int counter = 0;
    for (int root = 0; root < n; ++root) {
        if (index[root] != -1) continue;
        index[root] = low[root] = counter++;
        int root_children = 0;
        vector<pair<int, int>> frames{{root, -1}};
        while (!frames.empty()) {
            auto [u, in_edge] = frames.back();
            if (pos[u] < (int)adj[u].size()) {
                auto [v, e] = adj[u][pos[u]++];
                if (e == in_edge) continue;
                if (index[v] == -1) {
                    index[v] = low[v] = counter++;
                    frames.push_back({v, e});
                    if (u == root) ++root_children;
                } else {
                    low[u] = min(low[u], index[v]);
                }
            } else {
                frames.pop_back();
                if (frames.empty()) continue;
                int p = frames.back().first;
                low[p] = min(low[p], low[u]);
                if (low[u] > index[p]) result.bridges.push_back({min(p, u), max(p, u)});
                if (p != root && low[u] >= index[p]) cut[p] = 1;
            }
        }
        if (root_children >= 2) cut[root] = 1;
    }
    sort(result.bridges.begin(), result.bridges.end());
    for (int v = 0; v < n; ++v)
        if (cut[v]) result.cut_vertices.push_back(v);
    return result;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
pub struct Answer {
    pub bridges: Vec<(usize, usize)>,
    pub cut_vertices: Vec<usize>,
}

// Iterative DFS with low-links over edge ids (so parallel cables are not mistaken for the tree
// edge). Child u of p: low[u] > index[p] makes (p, u) a bridge; low[u] >= index[p] makes p a cut
// vertex, except the root, which is one when it has two or more DFS children.
pub fn solve(n: usize, edges: Vec<(usize, usize)>) -> Answer {
    const NONE: usize = usize::MAX;
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (e, &(u, v)) in edges.iter().enumerate() {
        if u != v {
            adj[u].push((v, e));
            adj[v].push((u, e));
        }
    }
    let (mut index, mut low, mut pos) = (vec![NONE; n], vec![0usize; n], vec![0usize; n]);
    let mut cut = vec![false; n];
    let mut bridges = Vec::new();
    let mut counter = 0;
    for root in 0..n {
        if index[root] != NONE {
            continue;
        }
        index[root] = counter;
        low[root] = counter;
        counter += 1;
        let mut root_children = 0;
        let mut frames: Vec<(usize, usize)> = vec![(root, NONE)];
        while let Some(&(u, in_edge)) = frames.last() {
            if pos[u] < adj[u].len() {
                let (v, e) = adj[u][pos[u]];
                pos[u] += 1;
                if e == in_edge {
                    continue;
                }
                if index[v] == NONE {
                    index[v] = counter;
                    low[v] = counter;
                    counter += 1;
                    frames.push((v, e));
                    if u == root {
                        root_children += 1;
                    }
                } else {
                    low[u] = low[u].min(index[v]);
                }
            } else {
                frames.pop();
                if let Some(&(p, _)) = frames.last() {
                    low[p] = low[p].min(low[u]);
                    if low[u] > index[p] {
                        bridges.push((p.min(u), p.max(u)));
                    }
                    if p != root && low[u] >= index[p] {
                        cut[p] = true;
                    }
                }
            }
        }
        if root_children >= 2 {
            cut[root] = true;
        }
    }
    bridges.sort_unstable();
    Answer { bridges, cut_vertices: (0..n).filter(|&v| cut[v]).collect() }
}
```

</details>

#### What it costs
`O(n + m)`: one DFS. Two related decompositions come out of the same numbers: removing all bridges leaves the
**2-edge-connected components** (no single cable failure splits them), and the cut vertices separate the
**biconnected components** (blocks), which you can collect with an edge stack during the same DFS. Contracting
2-edge-connected components gives the *bridge tree*, a standard tool for questions like "how many cables can fail
between a and b".

#### Pitfalls
- Skipping the parent **node** instead of the parent **edge**: doubled cables then look like bridges.
- Using `low[v]` instead of `index[v]` for back edges. For bridges both happen to work, but for cut vertices the
  `low[v]` version can be wrong; `index[v]` is always right.
- Treating the root like other nodes: the root always satisfies `low[c] >= index[root]`, so the rule would mark every
  root with a child as a cut vertex.
- A cut vertex is found once per child that it separates; collect them in a set, or you report it several times.
- Recursion depth: a path of 100,000 switches.
