#### The idea
**Centroid decomposition** turns "all paths in a tree" into "paths through one node" at `O(log n)` levels: each node
belongs to `O(log n)` pieces, so the total work is `O(n log n)` times the cost per node (here a sort, so
`O(n log² n)`). The same split answers "nearest marked node" queries, counts paths with a given weight sum, and solves
many "for every pair of nodes" tree problems.

```mermaid
flowchart TB
    T["tree"] --> C["centroid c"]
    C --> P1["piece 1 (≤ n/2)"]
    C --> P2["piece 2 (≤ n/2)"]
    C --> P3["piece 3 (≤ n/2)"]
    P1 --> C1["its centroid ..."]
```

#### A solution
```python
def solve(n, edges, k):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    removed = [False] * n
    size = [0] * n

    def pairs_within(dists):                 # pairs (i < j) with dists[i] + dists[j] <= k
        dists.sort()
        count, i, j = 0, 0, len(dists) - 1
        while i < j:
            if dists[i] + dists[j] <= k:
                count += j - i
                i += 1
            else:
                j -= 1
        return count

    def component(root):                     # BFS order and parents inside the current piece
        order, parent = [root], {root: -1}
        for u in order:
            for v in adj[u]:
                if not removed[v] and v != parent[u]:
                    parent[v] = u
                    order.append(v)
        return order, parent

    def depths(start, via):                  # distances from the centroid into one branch
        out, frontier, seen = [], [start], {start, via}
        d = 1
        while frontier and d <= k:
            out.extend([d] * len(frontier))
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if not removed[v] and v not in seen:
                        seen.add(v)
                        nxt.append(v)
            frontier, d = nxt, d + 1
        return out

    total, pieces = 0, [0]
    while pieces:
        order, parent = component(pieces.pop())
        for u in reversed(order):            # subtree sizes, then the centroid
            size[u] = 1 + sum(size[v] for v in adj[u] if not removed[v] and v != parent[u])
        half, c = len(order) // 2, order[0]
        while True:
            heavier = next((v for v in adj[c] if not removed[v] and v != parent[c] and size[v] > half), None)
            if heavier is None:
                break
            c = heavier
        everything = [0]                     # the centroid itself, at distance 0
        for v in adj[c]:
            if not removed[v]:
                branch = depths(v, c)
                total -= pairs_within(branch)   # both ends in one branch: their path avoids c
                everything += branch
        total += pairs_within(everything)
        removed[c] = True
        pieces.extend(v for v in adj[c] if not removed[v])
    return total
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <vector>
using namespace std;

// Centroid decomposition: count pairs through each centroid, minus pairs inside one branch.
long long solve(int n, vector<vector<int>>& edges, int k) {
    vector<vector<int>> adj(n);
    for (auto& e : edges) adj[e[0]].push_back(e[1]), adj[e[1]].push_back(e[0]);
    vector<char> removed(n, 0);
    vector<int> size(n), parent(n), dist(n), mark(n, -1);
    auto pairs_within = [&](vector<int>& d) {
        sort(d.begin(), d.end());
        long long count = 0;
        for (int i = 0, j = (int)d.size() - 1; i < j;) {
            if (d[i] + d[j] <= k) count += j - i, ++i;
            else --j;
        }
        return count;
    };
    long long total = 0;
    vector<int> pieces = {0}, order;
    int stamp = 0;
    while (!pieces.empty()) {
        int root = pieces.back();
        pieces.pop_back();
        order.assign(1, root);
        parent[root] = -1;
        for (size_t i = 0; i < order.size(); ++i)
            for (int v : adj[order[i]])
                if (!removed[v] && v != parent[order[i]]) parent[v] = order[i], order.push_back(v);
        for (int i = order.size() - 1; i >= 0; --i) {
            int u = order[i];
            size[u] = 1;
            for (int v : adj[u])
                if (!removed[v] && v != parent[u]) size[u] += size[v];
        }
        int half = order.size() / 2, c = root;
        for (bool moved = true; moved;) {
            moved = false;
            for (int v : adj[c])
                if (!removed[v] && v != parent[c] && size[v] > half) { c = v, moved = true; break; }
        }
        vector<int> everything = {0};
        for (int v : adj[c]) {
            if (removed[v]) continue;
            vector<int> branch, frontier = {v};
            ++stamp;
            mark[c] = mark[v] = stamp;
            for (int d = 1; !frontier.empty() && d <= k; ++d) {
                vector<int> next;
                for (int u : frontier) {
                    branch.push_back(d);
                    for (int w : adj[u])
                        if (!removed[w] && mark[w] != stamp) mark[w] = stamp, next.push_back(w);
                }
                frontier.swap(next);
            }
            total -= pairs_within(branch);
            everything.insert(everything.end(), branch.begin(), branch.end());
        }
        total += pairs_within(everything);
        removed[c] = 1;
        for (int v : adj[c])
            if (!removed[v]) pieces.push_back(v);
    }
    return total;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// Centroid decomposition: count pairs through each centroid, minus pairs inside one branch.
fn pairs_within(d: &mut Vec<usize>, k: usize) -> u64 {
    d.sort_unstable();
    let mut count = 0u64;
    if d.len() < 2 {
        return 0;
    }
    let (mut i, mut j) = (0usize, d.len() - 1);
    while i < j {
        if d[i] + d[j] <= k {
            count += (j - i) as u64;
            i += 1;
        } else {
            j -= 1;
        }
    }
    count
}

pub fn solve(n: usize, edges: Vec<(usize, usize)>, k: usize) -> u64 {
    const NONE: usize = usize::MAX;
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in &edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    let mut removed = vec![false; n];
    let mut size = vec![0usize; n];
    let mut parent = vec![NONE; n];
    let mut mark = vec![0usize; n];
    let mut stamp = 0usize;
    let mut total: i64 = 0;
    let mut pieces = vec![0usize];
    while let Some(root) = pieces.pop() {
        let mut order = vec![root];
        parent[root] = NONE;
        let mut i = 0;
        while i < order.len() {
            let u = order[i];
            for &v in &adj[u] {
                if !removed[v] && v != parent[u] {
                    parent[v] = u;
                    order.push(v);
                }
            }
            i += 1;
        }
        for &u in order.iter().rev() {
            size[u] = 1;
            for &v in &adj[u] {
                if !removed[v] && v != parent[u] {
                    size[u] += size[v];
                }
            }
        }
        let half = order.len() / 2;
        let mut c = root;
        loop {
            let next = adj[c].iter().cloned().find(|&v| !removed[v] && v != parent[c] && size[v] > half);
            match next {
                Some(v) => c = v,
                None => break,
            }
        }
        let mut everything = vec![0usize];
        for idx in 0..adj[c].len() {
            let v = adj[c][idx];
            if removed[v] {
                continue;
            }
            stamp += 1;
            mark[c] = stamp;
            mark[v] = stamp;
            let mut branch = Vec::new();
            let mut frontier = vec![v];
            let mut d = 1;
            while !frontier.is_empty() && d <= k {
                let mut next = Vec::new();
                for &u in &frontier {
                    branch.push(d);
                    for &w in &adj[u] {
                        if !removed[w] && mark[w] != stamp {
                            mark[w] = stamp;
                            next.push(w);
                        }
                    }
                }
                frontier = next;
                d += 1;
            }
            everything.extend_from_slice(&branch);
            total -= pairs_within(&mut branch, k) as i64;
        }
        total += pairs_within(&mut everything, k) as i64;
        removed[c] = true;
        for &v in &adj[c] {
            if !removed[v] {
                pieces.push(v);
            }
        }
    }
    total as u64
}
```

</details>

#### What it costs
`O(n log² n)` time and `O(n)` memory. Counting distances in a frequency array instead of sorting brings it to
`O(n log n)`. Small-to-large merging of depth counts is another `O(n log² n)` route.

#### Pitfalls
- Forgetting to subtract the pairs inside one branch: they are counted with a path through the centroid that does not exist.
- Picking any node instead of a centroid: on a path graph the recursion goes `n` levels deep and the total is quadratic.
- Recursing in Python on a 20,000-node chain: use explicit stacks and BFS orders.
- Counting ordered pairs, or pairing a host with itself.
