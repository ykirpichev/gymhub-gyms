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
