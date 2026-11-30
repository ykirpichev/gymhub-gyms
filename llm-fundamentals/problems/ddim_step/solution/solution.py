import numpy as np


def solve(x_t, eps_hat, abar_t, abar_prev):
    x = np.asarray(x_t, dtype=float)
    e = np.asarray(eps_hat, dtype=float)
    x0 = (x - np.sqrt(1 - abar_t) * e) / np.sqrt(abar_t)
    prev = np.sqrt(abar_prev) * x0 + np.sqrt(1 - abar_prev) * e
    return [prev.tolist(), x0.tolist()]
