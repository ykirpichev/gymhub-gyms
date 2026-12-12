import numpy as np


def solve(
    x0: list[float],
    eps: list[float],
    betas: list[float],
    t: int,
) -> list[float | list[float]]:
    abar = float(np.prod(1.0 - np.asarray(betas[: t + 1], dtype=float)))
    x = np.sqrt(abar) * np.asarray(x0, dtype=float) + np.sqrt(1 - abar) * np.asarray(eps, dtype=float)
    return [x.tolist(), abar]
