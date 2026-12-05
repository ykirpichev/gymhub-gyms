#### The idea
**Exchange lemma**: from a minimum spanning tree `T`, some strictly-second-best tree is `T + e − f` for one non-tree
edge `e` and one tree edge `f` on the cycle `e` closes. (Proof sketch: take a second-best tree `T'` that shares as
many edges with `T` as possible; if it differed in two or more edges, an exchange would give a tree in between that is
either cheaper than `T'` but still above `C`, or shares more edges.)

For a non-tree edge `e = (u, v, w)`, every tree edge `f` on the `u–v` path has `w(f) ≤ w` (else `T` would not be
minimum). The increase `w − w(f)` is smallest, and still **positive**, for

- `f` = the path maximum `m1`, when `m1 < w`;
- `f` = the largest path edge strictly below `m1`, when `m1 = w` (swapping out an edge of equal weight gives another
  minimum tree, which does not count).

```mermaid
flowchart LR
  n0((0)) -- "1" --- n1((1))
  n1 -- "2" --- n2((2))
  n2 -- "3" --- n3((3))
  n1 -. "add 1–3 (5): path max 3, so +2" .- n3
  n0 -. "add 0–2 (2): path max 2 = w, drop the 1 instead: +1" .- n2
```

In the example the tree costs 6. The edge `0–2` (cost 2) closes the cycle `0–1–2`, whose path edges cost `{1, 2}`.
Dropping the 2 gives another tree of cost 6, which does not count, so it drops the 1: `+1`. The edge `1–3` (cost 5)
closes `1–2–3` with maximum 3: `+2`. The answer is `6 + 1 = 7`.

To get the path values fast, binary lifting keeps for each jump the pair `(max, strict second max)` of edge weights,
and merging two jumps takes the top two distinct values of four.

#### A solution
```python
from collections import deque

NEG = float("-inf")


def top2(a1, a2, b1, b2):
    """Largest and strictly-second-largest of two (max, second) pairs."""
    m1 = a1 if a1 > b1 else b1
    m2 = a2 if a2 > b2 else b2
    if a1 != m1 and a1 > m2:
        m2 = a1
    if b1 != m1 and b1 > m2:
        m2 = b1
    return m1, m2


def solve(n, edges):
    uf = list(range(n))

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    order = sorted(range(len(edges)), key=lambda i: edges[i][2])
    in_tree = [False] * len(edges)
    adj = [[] for _ in range(n)]
    cost = taken = 0
    for i in order:
        u, v, w = edges[i]
        ru, rv = find(u), find(v)
        if ru != rv:
            uf[ru] = rv
            in_tree[i] = True
            adj[u].append((v, w))
            adj[v].append((u, w))
            cost += w
            taken += 1
    if taken != n - 1:
        return -1

    depth = [0] * n
    up0 = list(range(n))
    hi0, lo0 = [NEG] * n, [NEG] * n
    seen = [False] * n
    seen[0] = True
    queue = deque([0])
    while queue:
        u = queue.popleft()
        for v, w in adj[u]:
            if not seen[v]:
                seen[v] = True
                depth[v] = depth[u] + 1
                up0[v], hi0[v] = u, w
                queue.append(v)
    up, hi, lo = [up0], [hi0], [lo0]
    for _ in range(max(1, max(depth).bit_length()) - 1):
        pu, ph, pl = up[-1], hi[-1], lo[-1]
        nu, nh, nl = [0] * n, [0] * n, [0] * n
        for v in range(n):
            mid = pu[v]
            nu[v] = pu[mid]
            nh[v], nl[v] = top2(ph[v], pl[v], ph[mid], pl[mid])
        up.append(nu); hi.append(nh); lo.append(nl)
    levels = len(up)

    def path_top2(a, b):
        m1 = m2 = NEG
        if depth[a] < depth[b]:
            a, b = b, a
        diff, k = depth[a] - depth[b], 0
        while diff:
            if diff & 1:
                m1, m2 = top2(m1, m2, hi[k][a], lo[k][a])
                a = up[k][a]
            diff >>= 1
            k += 1
        if a != b:
            for k in range(levels - 1, -1, -1):
                if up[k][a] != up[k][b]:
                    m1, m2 = top2(m1, m2, hi[k][a], lo[k][a])
                    m1, m2 = top2(m1, m2, hi[k][b], lo[k][b])
                    a, b = up[k][a], up[k][b]
            m1, m2 = top2(m1, m2, hi0[a], lo0[a])
            m1, m2 = top2(m1, m2, hi0[b], lo0[b])
        return m1, m2

    best = None
    for i, (u, v, w) in enumerate(edges):
        if in_tree[i] or u == v:
            continue
        m1, m2 = path_top2(u, v)
        drop = m1 if m1 < w else m2
        if drop != NEG and (best is None or w - drop < best):
            best = w - drop
    return -1 if best is None else cost + best
```

#### What it costs
`O(m log m)` for Kruskal, `O(n log n)` for the tables and `O(log n)` per non-tree edge. With small `n`, a simpler
`O(n²)` method precomputes the path maximum between every pair with one DFS per root.

The non-strict version (any second tree, possibly equal cost) only needs the path maximum. The same machinery answers
"what does the MST cost if edge `e` must be used" (add `e`, drop the path maximum) and "how much can a tree edge's cost
rise before it leaves the MST" (the cheapest non-tree edge whose cycle covers it).

#### Pitfalls
- Dropping the path maximum when it **equals** `w`: that gives another minimum tree, not a strictly larger one.
- A second maximum that is not strict (`m2 == m1` when two path edges tie): the merge must skip equal values.
- Including self-loops as candidates: they close no useful cycle.
- Answering for a disconnected graph instead of returning `-1`.
