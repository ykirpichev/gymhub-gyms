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
