# The best speculation length

For acceptance rate `alpha` (strictly between 0 and 1) and a draft step costing `c` target steps, the speedup of
drafting `k` tokens per round is `E(k) / (k · c + 1)` with `E(k) = (1 − alpha^(k+1)) / (1 − alpha)`. Return
`[best_k, speedup]` for the `k` in `1 .. k_max` with the largest speedup (the smallest `k` on ties).
