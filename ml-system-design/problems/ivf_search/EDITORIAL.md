#### Approach

Two sorts. The first ranks cells by the distance from the query to their centroid, the second ranks the gathered
vectors by score. Both use an explicit tie-breaker so the output is deterministic.

#### What the numbers mean

Search cost is about `nlist` centroid comparisons plus `nprobe × N / nlist` vector scores. With `N = 10⁹`,
`nlist = 65,536` and `nprobe = 64`, that is about a million vector scores per query instead of a billion. Recall
rises quickly with `nprobe` and then flattens; the usual tuning curve plots recall@100 against latency for several
`nprobe` values and picks the knee.

#### Pitfalls

- Using dot product to choose cells when centroids have very different norms: a far but large centroid wins.
  Euclidean distance to the centroid is what k-means trained the cells for.
- Forgetting that each vector lives in exactly one cell, so a vector near a border is invisible unless its cell is
  probed.
