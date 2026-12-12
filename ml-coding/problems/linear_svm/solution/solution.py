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
