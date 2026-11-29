import numpy as np


def solve(diag, w0, lr, mu, tol, max_steps):
    h = np.asarray(diag, dtype=float)
    w = np.asarray(w0, dtype=float)
    v = np.zeros_like(w)
    if np.abs(w).max() < tol:
        return 0
    for step in range(1, max_steps + 1):
        v = mu * v + h * w
        w = w - lr * v
        if np.abs(w).max() < tol:
            return step
    return -1
