import numpy as np


def solve(x0, eps, betas, t):
    abar = float(np.prod(1.0 - np.asarray(betas[: t + 1], dtype=float)))
    x = np.sqrt(abar) * np.asarray(x0, dtype=float) + np.sqrt(1 - abar) * np.asarray(eps, dtype=float)
    return [x.tolist(), abar]
