import numpy as np

from gymkit.spec import Problem


def reference(X, y, lams):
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


def case(name, seed, n, d, lams, nonzero, corr=0.0, constant=False, offset=0.0, scales=False):
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(n, 1))
    X = np.sqrt(1 - corr) * rng.normal(size=(n, d)) + np.sqrt(corr) * shared
    w = np.zeros(d)
    w[rng.choice(d, nonzero, replace=False)] = rng.choice([-1, 1], nonzero) * rng.uniform(0.5, 3, nonzero)
    y = X @ w + offset + rng.normal(0, 0.5, n)
    if scales:
        X = X * rng.uniform(0.3, 5, d)
    if constant:
        X[:, d // 2] = 4.0
    return {"_name": name, "X": X.round(4).tolist(), "y": y.round(4).tolist(), "lams": lams}


def cases():
    return [
        case("three features, one real", 1, 30, 3, [0.5, 0.05], 1),
        case("penalties out of order, one above lam_max", 2, 40, 6, [0.1, 50.0, 1.0], 3, offset=100.0),
        case("a constant column", 3, 40, 5, [0.2, 0.02], 2, constant=True),
        case("correlated columns on different scales", 4, 80, 10, [1.0, 0.3, 0.1], 4, corr=0.8, scales=True),
        case("100 candidate features", 5, 200, 100, [1.0, 0.5, 0.25, 0.12, 0.06], 6),
    ]


def build():
    return Problem(slug="lasso_path", title="Trace the lasso path", difficulty="hard",
                   summary="Coordinate descent with soft-thresholding and warm starts.", params=["X", "y", "lams"],
                   reference=reference, functional_cases=cases, atol=1e-4, rtol=1e-5)
