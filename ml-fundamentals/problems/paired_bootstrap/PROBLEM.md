# A paired bootstrap

Estimate how much better model A is than model B with a paired bootstrap.

- `a`, `b`: per-example correctness (1 or 0) of the two models on the **same** test examples.
- `resamples`: a list of `R` index lists, each a resample of the test set with replacement (given, so the result is
  deterministic).
- `alpha`: e.g. `0.1` for a 90% interval.

For each resample, compute `mean(a[idx]) − mean(b[idx])`. Sort the `R` differences; the interval is
`[sorted[floor(alpha/2 · R)], sorted[ceil((1 − alpha/2) · R) − 1]]`. Return
`[observed_difference, lower, upper]`, where the observed difference uses all examples.
