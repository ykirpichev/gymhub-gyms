#### The idea
The hinge loss `max(0, 1 − y·f(x))` is zero for points safely on the right side (margin ≥ 1) and linear otherwise.
Its subgradient is `−y·x` for violators and 0 for the rest, so each step only looks at the violators, plus the
regulariser's `λw`. Compute the margins from the **current** parameters, pick the violators with a boolean mask, and
update `w` and `b` from the same snapshot.

#### A solution
```python
import numpy as np
from numpy.typing import NDArray


def solve(
    X: list[list[float]],
    y: list[int],
    lam: float,
    lr: float,
    steps: int,
) -> tuple[NDArray[np.float64], float, float]:
    features = np.asarray(X, dtype=np.float64)
    targets = np.asarray(y, dtype=np.float64)
    if not np.all((targets == 1) | (targets == -1)):
        raise ValueError("labels must be -1 or +1")
    n, d = features.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(steps):
        margins = targets * (features @ w + b)
        active = margins < 1  # margin exactly 1 contributes no hinge gradient
        grad_w = lam * w - (targets[active] @ features[active]) / n
        grad_b = -targets[active].sum() / n
        w = w - lr * grad_w
        b = b - lr * grad_b
    hinge = np.maximum(0.0, 1 - targets * (features @ w + b)).mean()
    return w, b, float(hinge + 0.5 * lam * w @ w)
```

`y[active] @ X[active]` is `Σ yᵢ xᵢ` over violators in one call.

#### What it costs
`O(N·D)` per step. The objective is convex but not differentiable at margin exactly 1, so plain subgradient descent
with a fixed step only gets near the optimum. Pegasos uses a decaying step `1/(λt)`; dual solvers (SMO, liblinear)
converge faster and expose the support vectors, the points with margin ≤ 1 that define the boundary.

#### Pitfalls
- `margins <= 1` instead of `< 1`: a point exactly on the margin then pulls the boundary.
- Regularising the bias.
- Forgetting `1/N` on the hinge part but keeping it on the loss, so the gradient and the objective disagree.
- Multiplying `y` by `X` row-wise and summing with a Python loop.

#### Follow-up answers

- **How does the kernel trick extend this to non-linear boundaries, and what does it cost at scale?** Replace dot products with a kernel `k(x, z)`, which acts as a dot product in a larger space. Training then works on an `N × N` kernel matrix, and prediction needs every support vector, so it does not scale to millions of rows.
- **What does the regularization strength do to the margin?** A larger `λ` shrinks `‖w‖`, which widens the margin `2 / ‖w‖` and accepts more violations. A small `λ` fits the training points more tightly.
- **Why are only the support vectors needed at prediction time?** At the optimum, `w` is a weighted sum of training points, and points strictly outside the margin have weight 0. Removing them changes nothing.
