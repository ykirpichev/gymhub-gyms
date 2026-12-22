import numpy as np


def solve(X, y, lams):
    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(y)
    yc = y - y.mean()
    U, s, _ = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    projected, squares = U.T @ yc, U ** 2
    errors = []
    for lam in lams:
        d = s ** 2 / (s ** 2 + lam)
        residual = yc - U @ (d * projected)
        leverage = squares @ d + 1 / n
        errors.append(float(np.mean((residual / (1 - leverage)) ** 2)))
    return [lams[int(np.argmin(errors))], errors]
