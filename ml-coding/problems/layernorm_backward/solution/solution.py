import numpy as np


def solve(x, gamma, beta, eps, dy):
    x = np.asarray(x, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    dy = np.asarray(dy, dtype=float)
    mu = x.mean(axis=1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * rstd
    dbeta = dy.sum(axis=0)
    dgamma = (dy * xhat).sum(axis=0)
    g = dy * gamma
    dx = rstd * (g - g.mean(axis=1, keepdims=True) - xhat * (g * xhat).mean(axis=1, keepdims=True))
    return [dx.tolist(), dgamma.tolist(), dbeta.tolist()]
