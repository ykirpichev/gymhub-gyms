# Search an IVF index

Write `solve(centroids, vectors, assign, query, nprobe, k)`, the search step of an inverted-file (IVF) index.

- `centroids`: `C` cell centroids (lists of `d` floats).
- `vectors`: `N` item vectors; `assign[i]` is the cell of vector `i`.
- `query`: `d` floats.

Pick the `nprobe` cells whose centroids have the **smallest squared Euclidean distance** to the query (ties: the lower
cell index first). Score every vector in those cells by its **dot product** with the query, and return the indices of
the `k` highest-scoring vectors, best first (ties: the lower vector index first). If fewer than `k` vectors are in the
probed cells, return all of them.

```
centroids = [[0, 0], [10, 0]], vectors = [[1, 0], [0, 1], [9, 0], [11, 1]], assign = [0, 0, 1, 1]
solve(centroids, vectors, assign, [1, 0], 1, 2) -> [0, 1]     # only cell 0 is searched
solve(centroids, vectors, assign, [1, 0], 2, 2) -> [3, 2]     # both cells: the big vectors win
```

The first call misses vectors 3 and 2, the true top two by dot product: that is the recall IVF trades for speed.

#### Follow-ups

- How do you choose `nlist`, and what happens to recall and latency as `nprobe` grows?
- Why is IVF usually trained with Euclidean k-means even when the search uses inner products?
