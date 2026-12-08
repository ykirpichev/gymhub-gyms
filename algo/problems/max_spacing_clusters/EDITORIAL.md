#### The idea
This is **single-linkage clustering**. Kruskal merges clusters from the closest pair up; stopped at `k` clusters, the
next edge it would add is the spacing `d*`. Any other split into `k` clusters separates two prompts that Kruskal had
already joined through edges of length at most `d*`, so one of those edges crosses the split and its spacing is at
most `d*`. The first `n − k` Kruskal edges are the minimum spanning tree minus its `k − 1` longest edges, so:
spacing = the `(k − 1)`-th largest MST edge.

```mermaid
flowchart LR
    A["MST over all prompts (array Prim)"] --> B["sort its n − 1 edge weights"]
    B --> C["cut the k − 1 longest: k clusters"]
    C --> D["answer: the shortest edge cut"]
```

#### A solution
```python
def solve(points, k):
    n = len(points)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    rest = list(range(1, n))
    best = [(xs[v] - xs[0]) ** 2 + (ys[v] - ys[0]) ** 2 for v in rest]
    tree = []                                      # weights of the MST edges
    while rest:
        j = min(range(len(rest)), key=best.__getitem__)
        tree.append(best[j])
        u = rest[j]
        rest[j], best[j] = rest[-1], best[-1]
        rest.pop()
        best.pop()
        ux, uy = xs[u], ys[u]
        best = [min(b, (xs[v] - ux) ** 2 + (ys[v] - uy) ** 2) for b, v in zip(best, rest)]
    tree.sort(reverse=True)
    return tree[k - 2]
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <climits>
#include <functional>
#include <vector>
using namespace std;

// Array Prim over all pairs, keeping the weight of every tree edge it adds; the spacing for k
// clusters is the (k - 1)-th largest of them.
long long solve(vector<vector<int>>& points, int k) {
    int n = points.size();
    auto dist = [&](int a, int b) {
        long long dx = points[a][0] - points[b][0], dy = points[a][1] - points[b][1];
        return dx * dx + dy * dy;
    };
    vector<long long> best(n, LLONG_MAX), tree;
    vector<char> in_tree(n, 0);
    best[0] = 0;
    for (int round = 0; round < n; ++round) {
        int u = -1;
        for (int v = 0; v < n; ++v)
            if (!in_tree[v] && (u == -1 || best[v] < best[u])) u = v;
        in_tree[u] = 1;
        if (round) tree.push_back(best[u]);
        for (int v = 0; v < n; ++v)
            if (!in_tree[v]) best[v] = min(best[v], dist(u, v));
    }
    sort(tree.begin(), tree.end(), greater<long long>());
    return tree[k - 2];
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Array Prim over all pairs, keeping the weight of every tree edge it adds; the spacing for k
// clusters is the (k - 1)-th largest of them.
pub fn solve(points: Vec<(i64, i64)>, k: usize) -> i64 {
    let n = points.len();
    let dist = |a: usize, b: usize| {
        let (dx, dy) = (points[a].0 - points[b].0, points[a].1 - points[b].1);
        dx * dx + dy * dy
    };
    let mut best = vec![i64::MAX; n];
    let mut in_tree = vec![false; n];
    let mut tree = Vec::with_capacity(n);
    best[0] = 0;
    for round in 0..n {
        let u = (0..n).filter(|&v| !in_tree[v]).min_by_key(|&v| best[v]).unwrap();
        in_tree[u] = true;
        if round > 0 {
            tree.push(best[u]);
        }
        for v in 0..n {
            if !in_tree[v] {
                best[v] = best[v].min(dist(u, v));
            }
        }
    }
    tree.sort_unstable_by(|a, b| b.cmp(a));
    tree[k - 2]
}
```

</details>

#### What it costs
`O(n²)` for Prim plus `O(n log n)` to sort the tree edges. Running Kruskal over all `n²/2` pairs gives the same answer
in `O(n² log n)` time and `O(n²)` memory. For millions of points, real systems use approximate nearest-neighbour
graphs (HNSW, k-d trees) to keep only a few candidate edges per point.

#### Pitfalls
- Returning the `k`-th largest edge instead of the `(k − 1)`-th: cutting `k − 1` edges gives `k` clusters.
- Using real distances with `sqrt`: squared distances keep everything exact and in the same order.
- Assuming distinct positions: duplicates give zero-length edges, which is fine.
