# Split a table with holes

Extend the split search to a whole node of a real table: several features, missing values and a minimum child weight.

`X[i][j]` is a number or `None`; `g[i]` and `h[i]` are row `i`'s gradient and hessian. A split `[feature, threshold, missing_left]` sends a row left if its value is `< threshold`. Rows with a missing value all go left if `missing_left` is true, otherwise right.

- Thresholds lie halfway between consecutive distinct values of the feature.
- Both children need a hessian sum of at least `min_child`.
- `gain = ½·(GL²/(HL+lam) + GR²/(HR+lam) − G²/(H+lam)) − gamma`

Return `[feature, threshold, missing_left, gain]` for a split with the highest gain, or `None` if no allowed split has a gain above `1e-9`. If several splits share the highest gain, any of them is accepted; the grader recomputes the gain of the split you return.
