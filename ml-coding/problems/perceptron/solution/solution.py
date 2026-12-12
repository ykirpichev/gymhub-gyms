import numpy as np
from numpy.typing import NDArray


def solve(
    X: list[list[float]],
    y: list[int],
    epochs: int,
) -> tuple[NDArray[np.float64], float, int]:
    features = np.asarray(X, dtype=np.float64)
    targets = np.asarray(y, dtype=np.float64)
    if not np.all((targets == 1) | (targets == -1)):
        raise ValueError("labels must be -1 or +1")
    w = np.zeros(features.shape[1])
    b = 0.0
    updates = 0
    for _ in range(epochs):
        for xi, yi in zip(features, targets):
            if yi * (xi @ w + b) <= 0:  # a zero margin is a mistake
                w += yi * xi
                b += yi
                updates += 1
    return w, b, updates
