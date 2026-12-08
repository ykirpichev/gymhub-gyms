#### The idea
**Cut property:** split the nodes into any two groups; the lightest edge crossing between them belongs to some minimum
spanning tree (swap it in for any heavier crossing edge and the tree only gets lighter). Kruskal applies this over and
over: scan edges from lightest to heaviest and keep each one that joins two different components. Each kept edge is
the lightest edge leaving its component, so every choice is safe.

```mermaid
flowchart LR
    A["sort edges by weight"] --> B["next edge u–v"]
    B --> C{"find(u) == find(v)?"}
    C -- "yes: would close a cycle" --> B
    C -- no --> D["union, add w, count + 1"]
    D --> E{"n − 1 edges?"}
    E -- no --> B
    E -- yes --> F["done"]
```

#### A solution
```python
def solve(n, edges):
    parent = list(range(n))
    size = [1] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    total = taken = 0
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        ru, rv = find(u), find(v)
        if ru == rv:
            continue                      # same component: skip (self-loops land here too)
        if size[ru] < size[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        size[ru] += size[rv]
        total += w
        taken += 1
        if taken == n - 1:
            break
    return total if taken == n - 1 else -1
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <numeric>
#include <vector>
using namespace std;

// Kruskal: edges by weight, union-find to skip edges inside a component.
long long solve(int n, vector<vector<int>>& edges) {
    vector<int> order(edges.size());
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) { return edges[a][2] < edges[b][2]; });
    vector<int> parent(n), size(n, 1);
    iota(parent.begin(), parent.end(), 0);
    auto find = [&](int x) {
        while (parent[x] != x) x = parent[x] = parent[parent[x]];
        return x;
    };
    long long total = 0;
    int taken = 0;
    for (int e : order) {
        if (taken == n - 1) break;
        int ru = find(edges[e][0]), rv = find(edges[e][1]);
        if (ru == rv) continue;
        if (size[ru] < size[rv]) swap(ru, rv);
        parent[rv] = ru;
        size[ru] += size[rv];
        total += edges[e][2];
        ++taken;
    }
    return taken == n - 1 ? total : -1;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
fn find(parent: &mut Vec<usize>, mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

// Kruskal: edges by weight, union-find to skip edges inside a component.
pub fn solve(n: usize, edges: Vec<(usize, usize, i64)>) -> i64 {
    let mut sorted = edges;
    sorted.sort_unstable_by_key(|e| e.2);
    let mut parent: Vec<usize> = (0..n).collect();
    let mut size = vec![1usize; n];
    let (mut total, mut taken) = (0i64, 0usize);
    for (u, v, w) in sorted {
        if taken == n - 1 {
            break;
        }
        let (mut ru, mut rv) = (find(&mut parent, u), find(&mut parent, v));
        if ru == rv {
            continue;
        }
        if size[ru] < size[rv] {
            std::mem::swap(&mut ru, &mut rv);
        }
        parent[rv] = ru;
        size[ru] += size[rv];
        total += w;
        taken += 1;
    }
    if taken == n - 1 { total } else { -1 }
}
```

</details>

#### What it costs
`O(m log m)` for the sort, then `O(m·α(n))` for the union-find work. Prim's algorithm with a heap is
`O(m log n)` and suits dense graphs or an adjacency list you already have. MSTs show up in clustering (single-linkage
clustering is Kruskal stopped early at `k` components), network design, and approximation algorithms for the
travelling salesman problem.

#### Pitfalls
- Returning the weight of a spanning **forest** when the graph is disconnected.
- Forgetting that weights can be negative: the tree still has `n − 1` edges, you do not take every negative edge.
- Treating `n = 1` as disconnected (zero edges are needed).
- Sorting with the default tuple order, which works, but `key=` on the weight avoids comparing node ids.
