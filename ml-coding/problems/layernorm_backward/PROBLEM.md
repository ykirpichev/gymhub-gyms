# LayerNorm backward

Write the backward pass of LayerNorm over the last axis of `x` (shape `N × D`):

```
mu = mean(x, axis=1);  var = mean((x - mu)**2, axis=1)   # biased variance
xhat = (x - mu) / sqrt(var + eps);  y = gamma * xhat + beta
```

Given `x`, `gamma` and `beta` (length `D`), `eps`, and the upstream gradient `dy` (`N × D`), return
`[dx, dgamma, dbeta]` as nested lists (or arrays) of shapes `N × D`, `D`, `D`.
