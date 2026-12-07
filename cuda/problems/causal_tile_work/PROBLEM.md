# Count the work of a causal tiling

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. To write the real kernel in CUDA and run it on a GPU, try [Causal flash attention](#/gym/gpu/causal_attention) in the CUDA kernels lab.

A causal attention kernel covers `T` query rows with query tiles of `bq` rows and the keys with key tiles of `bk`
columns (the last tile of each kind may be shorter). Query row `i` may attend to key `j` only when `j <= i`.

For a query tile with rows `q0 … q1` and a key tile with columns `k0 … k1` (inclusive):

- the pair is **visited** when at least one of its entries is allowed: `k0 <= q1`;
- a visited pair is a **diagonal** pair when at least one of its entries is masked: `k1 > q0`. Only these need the
  mask;
- a visited pair computes all `rows × columns` of its scores, allowed or not.

Return `[visited, diagonal, efficiency]`: the number of visited pairs, the number of diagonal pairs, and the fraction
of computed scores that are allowed, `(T (T + 1) / 2) / computed`.

Example: `solve(8, 4, 4)` → `[3, 2, 0.75]`: tiles (0,0) and (1,1) are diagonal, (1,0) is full, and 36 of the 48
computed scores are used.
