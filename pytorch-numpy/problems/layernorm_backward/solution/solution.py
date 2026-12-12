import numpy as np
from numpy.typing import NDArray


def solve(
    x: list[list[float]],
    gamma: list[float],
    beta: list[float],
    dy: list[list[float]],
    eps: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    inputs = np.asarray(x, dtype=np.float64)
    scale = np.asarray(gamma, dtype=np.float64)
    offset = np.asarray(beta, dtype=np.float64)
    upstream = np.asarray(dy, dtype=np.float64)
    mu = inputs.mean(axis=1, keepdims=True)
    var = ((inputs - mu) ** 2).mean(axis=1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (inputs - mu) * inv_std
    y = scale * x_hat + offset
    g = upstream * scale
    dx = inv_std * (g - g.mean(axis=1, keepdims=True) - x_hat * (g * x_hat).mean(axis=1, keepdims=True))
    return (y, dx, (upstream * x_hat).sum(axis=0), upstream.sum(axis=0))
