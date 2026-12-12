import numpy as np
from numpy.typing import NDArray


def solve(
    x: list[list[float]],
    W: list[list[float]],
    b: list[float],
    A: list[list[float]],
    B: list[list[float]],
    alpha: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, int]:
    inputs, base, bias, down, up = (np.asarray(v, dtype=np.float64) for v in (x, W, b, A, B))
    if inputs.ndim != 2 or base.ndim != 2 or down.ndim != 2 or up.ndim != 2 or bias.ndim != 1:
        raise ValueError("x, W, A, B must be 2-D and b 1-D")
    out_f, in_f = base.shape
    r = down.shape[0]
    if r < 1 or inputs.shape[1] != in_f or bias.shape[0] != out_f or down.shape[1] != in_f or up.shape != (out_f, r):
        raise ValueError("inconsistent shapes")
    scale = alpha / r
    y = inputs @ base.T + bias + scale * ((inputs @ down.T) @ up.T)
    W_merged = base + scale * (up @ down)
    return y, W_merged, r * (in_f + out_f), out_f * in_f
