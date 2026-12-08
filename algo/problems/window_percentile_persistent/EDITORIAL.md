#### The idea
**Persistence** keeps every old version of a data structure usable. For a tree, **path copying** does it cheaply: an
update copies only the nodes on the path from the root to the changed leaf, and the copies point at the old, shared
subtrees for everything else. Each version gets its own root, and an update costs `O(log n)` new nodes.

<figure class="diagram">
<svg viewBox="0 0 560 190" width="560" role="img" aria-label="Path copying: version 2 shares most nodes with version 1">
<g class="d-line">
<line x1="140" y1="40" x2="90" y2="90"/><line x1="140" y1="40" x2="200" y2="90"/>
<line x1="90" y1="90" x2="60" y2="145"/><line x1="90" y1="90" x2="120" y2="145"/>
<line x1="200" y1="90" x2="170" y2="145"/><line x1="200" y1="90" x2="230" y2="145"/>
<line x1="380" y1="40" x2="90" y2="90" class="d-dash"/><line x1="380" y1="40" x2="420" y2="90"/>
<line x1="420" y1="90" x2="170" y2="145" class="d-dash"/><line x1="420" y1="90" x2="460" y2="145"/>
</g>
<circle cx="140" cy="40" r="16" class="d-box"/><circle cx="90" cy="90" r="16" class="d-box"/><circle cx="200" cy="90" r="16" class="d-box"/>
<circle cx="60" cy="145" r="14" class="d-box"/><circle cx="120" cy="145" r="14" class="d-box"/><circle cx="170" cy="145" r="14" class="d-box"/><circle cx="230" cy="145" r="14" class="d-box"/>
<circle cx="380" cy="40" r="16" class="d-a"/><circle cx="420" cy="90" r="16" class="d-a"/><circle cx="460" cy="145" r="14" class="d-a"/>
<text x="140" y="14" class="d-text" text-anchor="middle">root v1</text><text x="380" y="14" class="d-text" text-anchor="middle">root v2</text>
<text x="460" y="178" class="d-muted" text-anchor="middle">new leaf (+1)</text>
<text x="280" y="178" class="d-muted" text-anchor="middle">dashed: v2 points at v1's nodes</text>
</svg>
<figcaption>Inserting into the rightmost leaf copies three nodes; the other four are shared with version 1.</figcaption>
</figure>

Here the structure is a **counting segment tree over value ranks**: leaf `x` counts how many values have rank `x`.
Version `i` contains the first `i` values of the trace. Counts subtract, so for the window `l..r` the count in any
node is `cnt_{r+1}(node) − cnt_l(node)`, and the `k`-th smallest walks down both versions in lockstep:

- `c = cnt(left child of b) − cnt(left child of a)`;
- if `k ≤ c`, go left; else `k −= c` and go right;
- at a leaf, the rank is the answer; map it back to the value.

#### A solution
```python
def solve(latency, queries):
    values = sorted(set(latency))
    rank = {v: i for i, v in enumerate(values)}
    m = len(values)
    left, right, cnt = [0], [0], [0]               # node 0: the empty tree, its own children

    def insert(prev, lo, hi, x):
        new = len(cnt)
        left.append(left[prev]); right.append(right[prev]); cnt.append(cnt[prev] + 1)
        root = new
        while lo < hi:                             # copy the path to leaf x, iteratively
            mid = (lo + hi) // 2
            if x <= mid:
                child = left[prev]
                nxt = len(cnt)
                left.append(left[child]); right.append(right[child]); cnt.append(cnt[child] + 1)
                left[new] = nxt
                prev, new, hi = child, nxt, mid
            else:
                child = right[prev]
                nxt = len(cnt)
                left.append(left[child]); right.append(right[child]); cnt.append(cnt[child] + 1)
                right[new] = nxt
                prev, new, lo = child, nxt, mid + 1
        return root

    roots = [0]
    for v in latency:
        roots.append(insert(roots[-1], 0, m - 1, rank[v]))

    out = []
    for l, r, k in queries:
        a, b = roots[l], roots[r + 1]
        lo, hi = 0, m - 1
        while lo < hi:
            mid = (lo + hi) // 2
            c = cnt[left[b]] - cnt[left[a]]
            if k <= c:
                a, b, hi = left[a], left[b], mid
            else:
                k -= c
                a, b, lo = right[a], right[b], mid + 1
        out.append(values[lo])
    return out
```

<details><summary>The same in C++</summary>

```cpp
#include <algorithm>
#include <vector>
using namespace std;

// A persistent segment tree over value ranks: version i counts the first i values. The counts of
// latency[l..r] in any rank range are version r+1 minus version l, so walk both trees down,
// going left while the k-th value is there.
vector<long long> solve(vector<long long>& latency, vector<vector<int>>& queries) {
    vector<long long> values(latency);
    sort(values.begin(), values.end());
    values.erase(unique(values.begin(), values.end()), values.end());
    int m = values.size();
    vector<int> left{0}, right{0}, cnt{0}, roots{0};
    auto clone = [&](int node) {
        left.push_back(left[node]), right.push_back(right[node]), cnt.push_back(cnt[node] + 1);
        return (int)cnt.size() - 1;
    };
    for (long long v : latency) {
        int x = lower_bound(values.begin(), values.end(), v) - values.begin();
        int prev = roots.back(), root = clone(prev), node = root, lo = 0, hi = m - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (x <= mid) {
                int child = clone(left[prev]);
                left[node] = child, prev = left[prev], node = child, hi = mid;
            } else {
                int child = clone(right[prev]);
                right[node] = child, prev = right[prev], node = child, lo = mid + 1;
            }
        }
        roots.push_back(root);
    }
    vector<long long> out;
    out.reserve(queries.size());
    for (auto& q : queries) {
        int a = roots[q[0]], b = roots[q[1] + 1], k = q[2], lo = 0, hi = m - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2, c = cnt[left[b]] - cnt[left[a]];
            if (k <= c) a = left[a], b = left[b], hi = mid;
            else k -= c, a = right[a], b = right[b], lo = mid + 1;
        }
        out.push_back(values[lo]);
    }
    return out;
}
```

</details>

<details><summary>The same in Rust</summary>

```rust
// A persistent segment tree over value ranks: version i counts the first i values. The counts of
// latency[l..r] in any rank range are version r+1 minus version l, so walk both trees down,
// going left while the k-th value is there.
pub fn solve(latency: Vec<i64>, queries: Vec<(usize, usize, usize)>) -> Vec<i64> {
    let mut values = latency.clone();
    values.sort_unstable();
    values.dedup();
    let m = values.len();
    let (mut left, mut right, mut cnt) = (vec![0usize], vec![0usize], vec![0usize]);
    let mut roots = vec![0usize];
    for &v in &latency {
        let x = values.binary_search(&v).unwrap();
        let mut prev = *roots.last().unwrap();
        let clone = |left: &mut Vec<usize>, right: &mut Vec<usize>, cnt: &mut Vec<usize>, node: usize| {
            left.push(left[node]);
            right.push(right[node]);
            cnt.push(cnt[node] + 1);
            cnt.len() - 1
        };
        let root = clone(&mut left, &mut right, &mut cnt, prev);
        let (mut node, mut lo, mut hi) = (root, 0, m - 1);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if x <= mid {
                let source = left[prev];
                let child = clone(&mut left, &mut right, &mut cnt, source);
                left[node] = child;
                prev = left[prev];
                node = child;
                hi = mid;
            } else {
                let source = right[prev];
                let child = clone(&mut left, &mut right, &mut cnt, source);
                right[node] = child;
                prev = right[prev];
                node = child;
                lo = mid + 1;
            }
        }
        roots.push(root);
    }
    queries
        .iter()
        .map(|&(l, r, k)| {
            let (mut a, mut b, mut k) = (roots[l], roots[r + 1], k);
            let (mut lo, mut hi) = (0, m - 1);
            while lo < hi {
                let mid = (lo + hi) / 2;
                let c = cnt[left[b]] - cnt[left[a]];
                if k <= c {
                    a = left[a];
                    b = left[b];
                    hi = mid;
                } else {
                    k -= c;
                    a = right[a];
                    b = right[b];
                    lo = mid + 1;
                }
            }
            values[lo]
        })
        .collect()
}
```

</details>

#### What it costs
`O(n log n)` time and memory to build (one path of `⌈log₂ m⌉ + 1` nodes per value) and `O(log n)` per query. The
alternatives: a **merge-sort tree** (each segment tree node keeps its sorted range) with binary search over the answer,
`O(log³ n)` per query; a **wavelet tree**, `O(log σ)` per query with less memory; or offline methods (parallel binary
search, Mo's algorithm) when queries are known in advance.

Persistence is useful beyond this: undoable edits and snapshots (version `i` of a config), functional languages'
immutable maps (path-copied balanced trees), and "what did the data look like at time `t`" queries.

#### Pitfalls
- Copying the whole tree per version: `O(n²)` memory.
- Forgetting coordinate compression: a tree over raw latencies up to `10^9` is much deeper, and raw values can be
  negative.
- Off-by-one between versions: the window `l..r` is `roots[r + 1] − roots[l]`, with `roots[0]` the empty tree.
- A recursive build with millions of Python function calls: correct but slow. The path is a simple loop.
