# The best split by XGBoost's gain

Find the best split of one feature with XGBoost's gain.

- `x`: the feature value of each example; `g`, `h`: their gradients and hessians.
- `lam`, `gamma`: the regularizers.

Sort the examples by `x`. Candidate thresholds lie halfway between consecutive **distinct** values; a threshold `t`
sends examples with `x < t` left. For each, compute
`gain = 0.5 · (GL²/(HL+lam) + GR²/(HR+lam) − (GL+GR)²/(HL+HR+lam)) − gamma`. Return `[threshold, gain]` for the
largest gain (the smaller threshold on ties), or `[None, 0.0]` if no candidate has a gain above 0.
