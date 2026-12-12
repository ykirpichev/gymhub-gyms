#### Approach

Keep `m` and `v` as arrays, loop over the gradients, and apply the five lines of the statement. The bias corrections
use the step number starting at 1. The decay term `lr · wd · w` uses `w` before the update, which is what PyTorch's
`AdamW` does (it multiplies `w` by `1 − lr · wd` first).

#### Why decoupled decay

With L2 regularization you would add `wd · w` to `g`. That term then goes through `m / √v`: for a parameter whose
gradients are large, `√v` is large and the decay is divided away. AdamW keeps the decay out of the adaptive
statistics, so every parameter decays at the same rate `lr · wd`.

The test with gradients 1 and 1000 shows the other half of Adam: both coordinates move by the same amount, because
Adam normalizes by the running RMS of each coordinate's gradient.

**Interview focus:** the bias correction and its step index; L2 versus decoupled decay.

#### Worked solution

```python
import numpy as np


def solve(
    w: list[float],
    grads: list[list[float]],
    lr: float,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
) -> list[float]:
    weights = np.asarray(w, dtype=float).copy()
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    for t, g in enumerate(grads, start=1):
        gradient = np.asarray(g, dtype=float)
        m = b1 * m + (1 - b1) * gradient
        v = b2 * v + (1 - b2) * gradient * gradient
        m_hat = m / (1 - b1 ** t)
        v_hat = v / (1 - b2 ** t)
        weights = weights - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * weights)
    return weights.tolist()
```
