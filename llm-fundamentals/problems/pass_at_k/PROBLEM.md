# The unbiased pass@k

For each problem you drew `n` samples and `c` of them were correct. Return the mean over problems of the unbiased
estimator `pass@k = 1 − C(n − c, k) / C(n, k)` (which is 1 when `n − c < k`). `problems` is a list of `[n, c]` pairs,
and `k ≤ n` for each.
