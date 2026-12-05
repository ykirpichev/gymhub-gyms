#### The idea
**Cycle property**: on any cycle, a narrowest link (bandwidth strictly below the others) is not needed by any widest
route, because the rest of the cycle offers a detour that is at least as wide. Removing such links until no cycle is
left yields a **maximum spanning forest**, and every widest-route value is preserved on it. On a tree there is only
one route, so a query is "the minimum edge on the tree path", which binary lifting answers with an extra table:

- `up[k][v]`: the `2^k`-th ancestor of `v`,
- `low[k][v]`: the narrowest link on those `2^k` steps, with `low[k][v] = min(low[k−1][v], low[k−1][up[k−1][v]])`.

```mermaid
flowchart LR
  n0((0)) -- "7" --- n2((2))
  n2 -- "5" --- n3((3))
  n3 -- "9" --- n1((1))
  n0 -. "4 (not in forest)" .- n1
  n1 -. "2 (not in forest)" .- n2
  n4((4))
```

The example's maximum spanning forest: links 9, 7 and 5 in one tree, host 4 alone. Query `0 → 3` walks `0–2–3`:
`min(7, 5) = 5`. Query `1 → 2` walks `1–3–2`: `min(9, 5) = 5`.

#### A solution
```python
from collections import deque


def solve(n, links, queries):
    parent_uf = list(range(n))

    def find(x):
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    adj = [[] for _ in range(n)]
    for u, v, b in sorted(links, key=lambda e: -e[2]):    # Kruskal, widest first
        ru, rv = find(u), find(v)
        if ru != rv:
            parent_uf[ru] = rv
            adj[u].append((v, b))
            adj[v].append((u, b))

    comp = [-1] * n
    depth = [0] * n
    up0 = list(range(n))
    low0 = [float("inf")] * n
    for root in range(n):                                  # BFS each tree of the forest
        if comp[root] != -1:
            continue
        comp[root] = root
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for v, b in adj[u]:
                if comp[v] == -1:
                    comp[v] = root
                    depth[v] = depth[u] + 1
                    up0[v], low0[v] = u, b
                    queue.append(v)

    up, low = [up0], [low0]
    for _ in range(max(1, max(depth).bit_length()) - 1):
        pu, pl = up[-1], low[-1]
        up.append([pu[pu[v]] for v in range(n)])
        low.append([min(pl[v], pl[pu[v]]) for v in range(n)])
    levels = len(up)

    answers = []
    for a, b in queries:
        if comp[a] != comp[b]:
            answers.append(-1)
            continue
        best = float("inf")
        if depth[a] < depth[b]:
            a, b = b, a
        diff, k = depth[a] - depth[b], 0
        while diff:
            if diff & 1:
                best = min(best, low[k][a])
                a = up[k][a]
            diff >>= 1
            k += 1
        if a != b:
            for k in range(levels - 1, -1, -1):
                if up[k][a] != up[k][b]:
                    best = min(best, low[k][a], low[k][b])
                    a, b = up[k][a], up[k][b]
            best = min(best, low0[a], low0[b])
        answers.append(best)
    return answers
```

#### What it costs
`O(m log m)` for the sort, `O(n log n)` for the tables, `O(log n)` per query. Two offline alternatives:

- **Kruskal reconstruction tree**: when Kruskal merges two components with a link of bandwidth `b`, create a new node
  with value `b` whose children are the two component roots. The answer for `a, b` is the value of their LCA.
- **Sorting queries**: process links from widest to narrowest; the answer to a query is the bandwidth of the link that
  first puts its two hosts in one component (with small-to-large merging of query sets, or parallel binary search).

The same structure with a **minimum** spanning tree answers "the smallest possible maximum edge" (minimax paths), for
example the lowest water level at which two points become connected.

#### Pitfalls
- Running a modified Dijkstra per query: correct (widest path is a Dijkstra variant) but `O(m log n)` per query.
- Taking the minimum only on the deeper node's side, or forgetting the last two edges into the LCA (`low0[a]` and
  `low0[b]`).
- Treating hosts in different trees as connected because the BFS gave both depth 0: compare components first.
- Recursion during the forest traversal.
