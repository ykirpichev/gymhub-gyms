# Ridge, and leaving one row out for free

```python
import numpy as np

rng = np.random.default_rng(1)
X = rng.normal(size=(12, 3))
y = X @ [2.0, -1.0, 0.0] + rng.normal(0, 0.5, 12)

H = X @ np.linalg.solve(X.T @ X, X.T)                   # y_hat = H y
residual = y - H @ y
shortcut = residual / (1 - np.diag(H))

refit = []
for i in range(12):
    keep = np.arange(12) != i
    w = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
    refit.append(y[i] - X[i] @ w)

assert np.allclose(shortcut, refit)
print("largest leverage", np.diag(H).max().round(2))
```

The program prints `largest leverage 0.81`.

Least squares predictions are a linear function of the targets, `ŷ = H y`. The diagonal entry `H[i, i]` is the **leverage** of row `i`: how much its own target pulls its prediction. Dividing the residual by `1 − H[i, i]` gives exactly the error you would see if that row had been left out. One fit replaces `n`.

Ridge adds `λ‖w‖²` and solves `(XᵀX + λI) w = Xᵀy`. The same identity holds, with `H` built from the regularized matrix. Two details matter in practice:

- **Don't penalize the intercept.** Shrinking it pulls every prediction toward zero for no reason. Centering `X` and `y` removes it from the problem.
- With the SVD `X = U S Vᵀ`, ridge multiplies component `j` by `s_j² / (s_j² + λ)`. One decomposition then serves every `λ`.
