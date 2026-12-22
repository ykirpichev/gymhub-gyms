# Trace the lasso path

You have 100 candidate features and want to see which survive as the penalty grows. For each `λ` in `lams`, minimize

`(1/(2n))·Σ (yᵢ − w·xᵢ − b)² + λ·Σ|w_j|`

with an unpenalized intercept `b`. Don't rescale the columns: the penalty applies to the weights as given.

Return `[lam_max, weights]`. `lam_max` is the smallest `λ` for which every weight is zero. `weights` has one list of `d` weights per `λ`, in the order of `lams` (which is not sorted). Weights must be within 0.0001 of the minimizer. A column can be constant; its weight is 0.
