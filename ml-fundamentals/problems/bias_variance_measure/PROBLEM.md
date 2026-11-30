# Bias and variance, measured

You trained the same model on `R` independent training sets and predicted the same `M` test points. `preds[r][m]` is
the prediction of run `r` at point `m`, and `truth[m]` the noise-free target at that point.

For each point, the mean prediction is `mean_r preds[r][m]`;
`bias² = mean_m (mean prediction − truth)²` and
`variance = mean_m mean_r (preds[r][m] − mean prediction)²` (population variance).

Return `[bias2, variance]`.
