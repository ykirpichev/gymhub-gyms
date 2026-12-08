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

#### What it costs
`O(n log² n)` time and `O(n)` memory. Counting distances in a frequency array instead of sorting brings it to
`O(n log n)`. Small-to-large merging of depth counts is another `O(n log² n)` route.

#### Pitfalls
- Forgetting to subtract the pairs inside one branch: they are counted with a path through the centroid that does not exist.
- Picking any node instead of a centroid: on a path graph the recursion goes `n` levels deep and the total is quadratic.
- Recursing in Python on a 20,000-node chain: use explicit stacks and BFS orders.
- Counting ordered pairs, or pairing a host with itself.
