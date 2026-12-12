#### Approach

`dbeta` and `dgamma` are easy: each output element uses `beta[j]` and `gamma[j]` once, so sum `dy` and `dy · xhat`
over the batch. For `dx`, write `g = dy · gamma` (the gradient arriving at `xhat`) and differentiate through
`xhat = (x − mu) · rstd`. Every `x_i` affects the output three ways: directly, through `mu` and through `var`. The
direct path gives `rstd · g`; the path through `mu` subtracts the mean of `g`; the path through `var` subtracts
`xhat · mean(g · xhat)`. All three scaled by `rstd`:

$$dx = \mathrm{rstd}\,\big(g - \overline{g} - \hat x\, \overline{g \hat x}\big)$$

Two consequences are worth saying out loud: the rows of `dx` sum to zero (shifting a row does not change LayerNorm's
output), and `dx` is orthogonal to `xhat` (scaling a row does not either). The first test shows the first one.

#### Checking it

Perturb one `x[i][j]` by `±1e-5`, compute `sum(dy · y)` both times, and compare the central difference with `dx[i][j]`.
Relative errors near `1e-8` in float64 mean the formula is right.

**Interview focus:** the three paths through `mu` and `var`, and a gradient check.

**Follow-ups:** What changes for RMSNorm? (No mean path: `dx = rstd · (g − xhat · mean(g · xhat))`.) Why do fused
kernels recompute `xhat` in the backward pass instead of saving it? (It is cheaper to recompute from `mu` and `rstd`
than to store an `N × D` tensor.)

#### Worked solution

```python
import numpy as np


def solve(
    x: list[list[float]],
    gamma: list[float],
    beta: list[float],
    eps: float,
    dy: list[list[float]],
) -> list[list[list[float]] | list[float]]:
    inputs = np.asarray(x, dtype=float)
    scale = np.asarray(gamma, dtype=float)
    upstream = np.asarray(dy, dtype=float)
    mu = inputs.mean(axis=1, keepdims=True)
    var = ((inputs - mu) ** 2).mean(axis=1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xhat = (inputs - mu) * rstd
    dbeta = upstream.sum(axis=0)
    dgamma = (upstream * xhat).sum(axis=0)
    g = upstream * scale
    dx = rstd * (g - g.mean(axis=1, keepdims=True) - xhat * (g * xhat).mean(axis=1, keepdims=True))
    return [dx.tolist(), dgamma.tolist(), dbeta.tolist()]
```
