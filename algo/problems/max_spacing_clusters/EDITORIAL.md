#### The idea
This is **single-linkage clustering**. Kruskal merges clusters from the closest pair up; stopped at `k` clusters, the
next edge it would add is the spacing `d*`. Any other split into `k` clusters separates two prompts that Kruskal had
already joined through edges of length at most `d*`, so one of those edges crosses the split and its spacing is at
most `d*`. The first `n − k` Kruskal edges are the minimum spanning tree minus its `k − 1` longest edges, so:
spacing = the `(k − 1)`-th largest MST edge.

```mermaid
flowchart LR
    A["MST over all prompts (array Prim)"] --> B["sort its n − 1 edge weights"]
    B --> C["cut the k − 1 longest: k clusters"]
    C --> D["answer: the shortest edge cut"]
```

#### A solution
```python
def solve(points, k):
    n = len(points)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    rest = list(range(1, n))
    best = [(xs[v] - xs[0]) ** 2 + (ys[v] - ys[0]) ** 2 for v in rest]
    tree = []                                      # weights of the MST edges
    while rest:
        j = min(range(len(rest)), key=best.__getitem__)
        tree.append(best[j])
        u = rest[j]
        rest[j], best[j] = rest[-1], best[-1]
        rest.pop()
        best.pop()
        ux, uy = xs[u], ys[u]
        best = [min(b, (xs[v] - ux) ** 2 + (ys[v] - uy) ** 2) for b, v in zip(best, rest)]
    tree.sort(reverse=True)
    return tree[k - 2]
```

#### What it costs
`O(n²)` for Prim plus `O(n log n)` to sort the tree edges. Running Kruskal over all `n²/2` pairs gives the same answer
in `O(n² log n)` time and `O(n²)` memory. For millions of points, real systems use approximate nearest-neighbour
graphs (HNSW, k-d trees) to keep only a few candidate edges per point.

#### Pitfalls
- Returning the `k`-th largest edge instead of the `(k − 1)`-th: cutting `k − 1` edges gives `k` clusters.
- Using real distances with `sqrt`: squared distances keep everything exact and in the same order.
- Assuming distinct positions: duplicates give zero-length edges, which is fine.
