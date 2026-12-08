#### The idea
**Prim's algorithm** grows one tree. The cheapest edge leaving the tree is always in some minimum spanning tree (the
cut property, as in Kruskal), so taking it is safe. With an adjacency list and a heap that is `O(m log n)`, but a
complete graph has `m = n²/2` edges. The array version keeps `best[v]`, the cheapest edge from `v` into the tree,
and scans it each round: `O(n²)` total, which is optimal when every pair is an edge.

```mermaid
flowchart LR
    A["tree = {0}"] --> B["pick v outside with the smallest best[v]"]
    B --> C["total += best[v]; move v into the tree"]
    C --> D["best[w] = min(best[w], dist(v, w)) for w outside"]
    D --> B
```

#### A solution
```python
def solve(points):
    n = len(points)
    if n <= 1:
        return 0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    rest = list(range(1, n))                       # racks outside the tree
    best = [abs(xs[v] - xs[0]) + abs(ys[v] - ys[0]) for v in rest]
    total = 0
    while rest:
        j = min(range(len(rest)), key=best.__getitem__)
        total += best[j]
        u = rest[j]
        rest[j], best[j] = rest[-1], best[-1]      # remove slot j in O(1)
        rest.pop()
        best.pop()
        ux, uy = xs[u], ys[u]
        best = [min(b, abs(xs[v] - ux) + abs(ys[v] - uy)) for b, v in zip(best, rest)]
    return total
```

<details><summary>The same in C++</summary>

```cpp
#include <climits>
#include <cstdlib>
#include <vector>
using namespace std;

// Array Prim for a complete graph: best[v] is the cheapest cable from v into the tree. Each round
// takes the cheapest outside rack and lowers best[] through it. O(n^2) time, O(n) memory.
long long solve(vector<vector<int>>& points) {
    int n = points.size();
    vector<long long> best(n, LLONG_MAX);
    vector<char> in_tree(n, 0);
    best[0] = 0;
    long long total = 0;
    for (int round = 0; round < n; ++round) {
        int u = -1;
        for (int v = 0; v < n; ++v)
            if (!in_tree[v] && (u == -1 || best[v] < best[u])) u = v;
        in_tree[u] = 1;
        total += best[u];
        for (int v = 0; v < n; ++v) {
            if (in_tree[v]) continue;
            long long d = llabs((long long)points[u][0] - points[v][0]) + llabs((long long)points[u][1] - points[v][1]);
            if (d < best[v]) best[v] = d;
        }
    }
    return total;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Array Prim for a complete graph: best[v] is the cheapest cable from v into the tree. Each round
// takes the cheapest outside rack and lowers best[] through it. O(n^2) time, O(n) memory.
pub fn solve(points: Vec<(i64, i64)>) -> i64 {
    let n = points.len();
    let mut best = vec![i64::MAX; n];
    let mut in_tree = vec![false; n];
    best[0] = 0;
    let mut total = 0;
    for _ in 0..n {
        let u = (0..n).filter(|&v| !in_tree[v]).min_by_key(|&v| best[v]).unwrap();
        in_tree[u] = true;
        total += best[u];
        let (ux, uy) = points[u];
        for v in 0..n {
            if !in_tree[v] {
                let d = (points[v].0 - ux).abs() + (points[v].1 - uy).abs();
                if d < best[v] {
                    best[v] = d;
                }
            }
        }
    }
    total
}
```

</details>

#### What it costs
`O(n²)` time and `O(n)` memory. Kruskal on the same input lists and sorts `n²/2` edges: `O(n² log n)` time and
`O(n²)` memory, about 1.1 million edges for the benchmark. On a sparse graph the trade flips: heap-based Prim is
`O(m log n)` and Kruskal `O(m log m)`, both fine. Removing the `k − 1` most expensive tree edges splits the racks
into `k` clusters as far apart as possible, which is the next exercise.

#### Pitfalls
- Building every pair as an edge and running Kruskal or a heap: it works for small halls but runs out of time and memory on the benchmark.
- Overflowing a 32-bit total in C++ or Rust: 1,500 racks with cables near 10⁶ each pass 2³¹.
- Updating `best` with the distance to the start rack instead of to the rack just added.
