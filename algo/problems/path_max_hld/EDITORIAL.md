#### The idea
The light-edge bound is what makes it work: crossing a light edge from parent to child, the subtree at least halves,
so any path crosses `O(log n)` light edges and `O(log n)` chains, each a segment-tree range: `O(log² n)` per query,
`O(log n)` per update. The same layout supports path sums, path assignments (with lazy propagation) and subtree
queries (a subtree is also one contiguous block in this order).

```mermaid
flowchart TB
    R["0"] ==>|heavy| A["1"]
    R -->|light| B["2"]
    A ==>|heavy| C["3"]
    A -->|light| D["4"]
    B ==>|heavy| E["5"]
```

#### A solution
```python
def solve(n, edges, values, queries):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    parent, depth, order = [-1] * n, [0] * n, [0]
    for u in order:                          # BFS order from the root 0
        for v in adj[u]:
            if v != parent[u]:
                parent[v], depth[v] = u, depth[u] + 1
                order.append(v)
    size, heavy = [1] * n, [-1] * n
    for u in reversed(order):
        p = parent[u]
        if p >= 0:
            size[p] += size[u]
            if heavy[p] < 0 or size[u] > size[heavy[p]]:
                heavy[p] = u
    head, pos = [0] * n, [0] * n
    nxt, stack = 0, [0]
    while stack:                             # every chain gets consecutive positions
        top = stack.pop()
        v = top
        while v >= 0:
            head[v], pos[v] = top, nxt
            nxt += 1
            for w in adj[v]:
                if w != parent[v] and w != heavy[v]:
                    stack.append(w)
            v = heavy[v]
    seg = [float("-inf")] * (2 * n)          # iterative max segment tree over positions
    for v in range(n):
        seg[n + pos[v]] = values[v]
    for i in range(n - 1, 0, -1):
        seg[i] = max(seg[2 * i], seg[2 * i + 1])

    def range_max(lo, hi):                   # inclusive positions
        best = float("-inf")
        lo += n
        hi += n + 1
        while lo < hi:
            if lo & 1:
                best = max(best, seg[lo]); lo += 1
            if hi & 1:
                hi -= 1; best = max(best, seg[hi])
            lo >>= 1
            hi >>= 1
        return best

    out = []
    for kind, a, b in queries:
        if kind == 0:                        # set the value of node a to b
            i = pos[a] + n
            seg[i] = b
            i >>= 1
            while i:
                seg[i] = max(seg[2 * i], seg[2 * i + 1])
                i >>= 1
            continue
        best = float("-inf")
        while head[a] != head[b]:            # lift the endpoint whose chain head is deeper
            if depth[head[a]] < depth[head[b]]:
                a, b = b, a
            best = max(best, range_max(pos[head[a]], pos[a]))
            a = parent[head[a]]
        if depth[a] > depth[b]:
            a, b = b, a
        out.append(max(best, range_max(pos[a], pos[b])))
    return out
```

#### What it costs
`O(n)` to decompose, `O(log² n)` per path query and `O(log n)` per update, `O(n)` memory. Link-cut trees handle a
changing tree shape at `O(log n)` amortised; for a static tree without updates, binary lifting stores path maxima
directly (see "Widest route between hosts").

#### Pitfalls
- Recursing to compute sizes on a 50,000-node chain: Python's recursion limit. Use an explicit order.
- Laying out chains so a heavy child does not follow its parent: ranges stop being contiguous.
- Lifting the endpoint with the deeper node instead of the deeper chain head.
- Starting the maximum at `0` when temperatures can be negative.
