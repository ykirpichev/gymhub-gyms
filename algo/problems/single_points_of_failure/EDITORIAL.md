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
