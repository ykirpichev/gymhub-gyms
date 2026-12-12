import numpy as np
from numpy.typing import NDArray


def solve(
    X: list[list[float]],
    y: list[float],
    lr: float,
    steps: int,
) -> tuple[NDArray[np.float64], float, list[float]]:
    features = np.asarray(X, dtype=np.float64)
    targets = np.asarray(y, dtype=np.float64)
    n, d = features.shape
    if targets.shape != (n,):
        raise ValueError("y must have one target per row of X")
    w = np.zeros(d)
    b = 0.0
    losses = []
    for _ in range(steps):
        err = features @ w + b - targets
        losses.append(float(np.mean(err ** 2)))
        w = w - lr * (2.0 / n) * (features.T @ err)
        b = b - lr * (2.0 / n) * err.sum()
    err = features @ w + b - targets
    losses.append(float(np.mean(err ** 2)))
    return w, float(b), losses
