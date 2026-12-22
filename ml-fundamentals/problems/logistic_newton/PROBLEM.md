# Fit a churn model in ten steps

Minimize the regularized logistic loss

`Σ [log(1 + exp(zᵢ)) − yᵢ zᵢ] + (l2/2)·‖w‖²`, with `zᵢ = w·xᵢ + b` and `yᵢ` in `{0, 1}`.

The intercept isn't penalized. Return `[w₁, …, w_d, b]`, each within 0.0001 of the minimizer (relative or absolute).

Real churn tables have features on very different scales (months, dollars, bytes), so plain gradient descent stalls, and some cases are perfectly separable. Both classes are always present, and `l2 > 0`.
