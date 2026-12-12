import numpy as np
from numpy.typing import NDArray


def solve(x: list[list[float]], positions: list[int], base: float) -> NDArray[np.float64]:
    inputs = np.asarray(x, dtype=float)
    d = inputs.shape[1]
    theta = base ** (-2.0 * np.arange(d // 2) / d)
    ang = np.asarray(positions, dtype=float)[:, None] * theta[None, :]
    c, s = np.cos(ang), np.sin(ang)
    even, odd = inputs[:, 0::2], inputs[:, 1::2]
    out = np.empty_like(inputs)
    out[:, 0::2] = even * c - odd * s
    out[:, 1::2] = even * s + odd * c
    return out
