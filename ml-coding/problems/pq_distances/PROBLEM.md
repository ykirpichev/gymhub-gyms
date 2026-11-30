# Product quantization distances

Encode vectors with product quantization and compute asymmetric distances.

- `codebooks`: `m` codebooks; codebook `s` is a list of sub-centroids of width `w`. Vectors have width `m · w`, and
  sub-vector `s` is columns `s·w .. (s+1)·w - 1`.
- `vectors`: the items to encode; `query`: one vector (not quantized).

Encode each item by replacing each sub-vector with the index of its nearest sub-centroid (squared Euclidean, ties by
lower index). Then, for the query, build a table `T[s][c] = ||query_s - codebook[s][c]||²` and approximate each item's
squared distance as `Σ_s T[s][code[s]]`.

Return `[codes, distances]`: the list of codes (one list of `m` ints per item) and the approximate distances.
