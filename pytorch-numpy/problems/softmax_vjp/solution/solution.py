import numpy as np
from numpy.typing import NDArray


def solve(
    x: list[list[float]],
    g: list[list[float]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x = np.asarray(x, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    s = e / e.sum(axis=1, keepdims=True)
    dx = s * (g - (g * s).sum(axis=1, keepdims=True))
    return (s, dx)
