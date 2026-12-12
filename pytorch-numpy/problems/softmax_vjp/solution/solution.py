import numpy as np
from numpy.typing import NDArray


def solve(
    x: list[list[float]],
    g: list[list[float]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    scores = np.asarray(x, dtype=np.float64)
    upstream = np.asarray(g, dtype=np.float64)
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    s = e / e.sum(axis=1, keepdims=True)
    dx = s * (upstream - (upstream * s).sum(axis=1, keepdims=True))
    return (s, dx)
