import numpy as np


def solve(X, y, lams):
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, d = X.shape
    X = X - X.mean(axis=0)
    y = y - y.mean()
    a = (X ** 2).sum(axis=0) / n
    active = [j for j in range(d) if a[j] > 1e-12]
    lam_max = float(np.max(np.abs(X.T @ y)) / n)

    w, r = np.zeros(d), y.copy()
    out = [None] * len(lams)
    for i in sorted(range(len(lams)), key=lambda i: -lams[i]):
        lam = lams[i]
        for _ in range(20000):
            biggest = 0.0
            for j in active:
                rho = X[:, j] @ r / n + a[j] * w[j]
                new = np.sign(rho) * max(abs(rho) - lam, 0.0) / a[j]
                change = new - w[j]
                if change:
                    r -= change * X[:, j]
                    w[j] = new
                    biggest = max(biggest, abs(change) * np.sqrt(a[j]))
            if biggest < 1e-9:
                break
        out[i] = w.tolist()
    return [lam_max, out]
