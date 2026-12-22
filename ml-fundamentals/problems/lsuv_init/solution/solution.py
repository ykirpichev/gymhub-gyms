import numpy as np


def solve(X, weights):
    x = np.asarray(X, float)
    factors, sizes = [], []
    for W in weights:
        z = x @ np.asarray(W, float)
        std = float(z.std())
        factor = 1.0 if std < 1e-8 else 1.0 / std
        z = z * factor
        x = np.maximum(z, 0) + (x if z.shape == x.shape else 0)
        factors.append(factor)
        sizes.append(float(np.sqrt(np.mean(x ** 2))))
    return [factors, sizes]
