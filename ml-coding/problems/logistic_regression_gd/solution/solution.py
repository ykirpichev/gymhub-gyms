import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


def sigmoid(z: FloatArray) -> FloatArray:
    e = np.exp(-np.abs(z))  # in (0, 1]: never overflows
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def solve(
    X: list[list[float]],
    y: list[int],
    lr: float,
    steps: int,
    l2: float = 0.0,
    threshold: float = 0.5,
) -> tuple[NDArray[np.float64], float, float, NDArray[np.int64]]:
    features = np.asarray(X, dtype=np.float64)
    targets = np.asarray(y, dtype=np.float64)
    n, d = features.shape
    if targets.shape != (n,) or not np.all((targets == 0) | (targets == 1)):
        raise ValueError("y must hold N labels, each 0 or 1")
    w = np.zeros(d)
    b = 0.0
    for _ in range(steps):
        err = sigmoid(features @ w + b) - targets
        w = w - lr * (features.T @ err / n + l2 * w)
        b = b - lr * err.mean()
    z = features @ w + b
    # -[targets log p + (1 - targets) log(1 - p)] = log(1 + e^z) - targets z, with log(1 + e^z) = logaddexp(0, z)
    loss = float(np.mean(np.logaddexp(0.0, z) - targets * z) + 0.5 * l2 * (w @ w))
    preds = (sigmoid(z) >= threshold).astype(np.int64)
    return w, float(b), loss, preds
