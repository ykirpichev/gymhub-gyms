import numpy as np


def solve(
    x: list[list[float]],
    gamma: list[float],
    beta: list[float],
    eps: float,
    dy: list[list[float]],
) -> list[list[list[float]] | list[float]]:
    inputs = np.asarray(x, dtype=float)
    scale = np.asarray(gamma, dtype=float)
    upstream = np.asarray(dy, dtype=float)
    mu = inputs.mean(axis=1, keepdims=True)
    var = ((inputs - mu) ** 2).mean(axis=1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xhat = (inputs - mu) * rstd
    dbeta = upstream.sum(axis=0)
    dgamma = (upstream * xhat).sum(axis=0)
    g = upstream * scale
    dx = rstd * (g - g.mean(axis=1, keepdims=True) - xhat * (g * xhat).mean(axis=1, keepdims=True))
    return [dx.tolist(), dgamma.tolist(), dbeta.tolist()]
