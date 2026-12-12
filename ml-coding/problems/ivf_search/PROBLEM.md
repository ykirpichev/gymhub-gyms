# Search an IVF index

A search query lands closest to an empty cell. Your implementation must still honor the probe budget and return only candidates it actually visited.

Search an inverted-file index.

- `centroids`: `nlist` vectors.
- `cells`: `nlist` lists of item ids; `cells[c]` holds the items assigned to centroid `c`.
- `vectors`: the item vectors, indexed by id.
- `query`, `nprobe`, `k`.

Probe the `nprobe` centroids closest to `query` (squared Euclidean distance, ties by lower index), compute exact
distances to every item in those cells, and return the ids of the `k` closest (ties by lower id), closest first. If the
probed cells hold fewer than `k` items, return all of them.
