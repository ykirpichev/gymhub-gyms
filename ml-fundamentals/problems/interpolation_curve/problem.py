import numpy as np

from gymkit.spec import Problem


def reference(X, y, X_test, y_test, V, widths, ridge):
    X, y, X_test, y_test, V = (np.asarray(a, float) for a in (X, y, X_test, y_test, V))
    train, test = [], []
    for k in widths:
        F = np.maximum(X @ V[:, :k], 0) / np.sqrt(k)
        T = np.maximum(X_test @ V[:, :k], 0) / np.sqrt(k)
        A, b = F, y
        if ridge > 0:
            A = np.vstack([F, np.sqrt(ridge) * np.eye(k)])
            b = np.concatenate([y, np.zeros(k)])
        w = np.linalg.lstsq(A, b, rcond=None)[0]
        train.append(float(np.mean((F @ w - y) ** 2)))
        test.append(float(np.mean((T @ w - y_test) ** 2)))
    return [train, test, widths[int(np.argmax(test))]]


def case(name, seed, n, widths, ridge, noise, d=20, n_test=200):
    rng = np.random.default_rng(seed)
    w = 0.2 * rng.normal(size=d)

    def sample(rows, noise):
        X = rng.normal(size=(rows, d))
        return X.round(4), (np.sin(X @ w) + rng.normal(0, noise, rows)).round(4)

    X, y = sample(n, noise)
    X_test, y_test = sample(n_test, 0.0)
    V = rng.normal(size=(d, max(widths))).round(4)
    return {"_name": name, "X": X.tolist(), "y": y.tolist(), "X_test": X_test.tolist(), "y_test": y_test.tolist(),
            "V": V.tolist(), "widths": widths, "ridge": ridge}


def cases():
    return [
        case("smaller than the data", 1, 30, [2, 5, 10], 0.0, 0.1, n_test=20),
        case("larger than the data", 2, 15, [60, 200], 0.0, 0.1, n_test=20),
        case("across the peak", 7, 40, [5, 10, 20, 40, 80, 160, 640], 0.0, 0.1),
        case("ridge flattens the peak", 7, 40, [5, 10, 20, 40, 80, 160, 640], 0.05, 0.1),
        case("widths out of order", 5, 25, [100, 25, 3], 0.001, 0.2, n_test=50),
    ]


def build():
    return Problem(slug="interpolation_curve", title="Draw the double descent curve", difficulty="hard",
                   summary="Random-feature regression across the interpolation threshold.",
                   params=["X", "y", "X_test", "y_test", "V", "widths", "ridge"], reference=reference,
                   functional_cases=cases, atol=1e-5, rtol=1e-3)
