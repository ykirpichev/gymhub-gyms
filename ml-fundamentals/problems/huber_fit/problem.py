import numpy as np

from gymkit.spec import Problem


def reference(X, y, delta):
    A = np.column_stack([np.asarray(X, float), np.ones(len(y))])
    y = np.asarray(y, float)
    theta = np.linalg.lstsq(A, y, rcond=None)[0]
    for _ in range(5000):
        r = y - A @ theta
        root = np.sqrt(delta / np.maximum(np.abs(r), delta))
        new = np.linalg.lstsq(A * root[:, None], y * root, rcond=None)[0]
        done = np.max(np.abs(new - theta)) < 1e-10
        theta = new
        if done:
            break
    return theta.tolist()


def case(name, seed, n, d, delta, bad, size, noise=0.2, scale=1.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)) * scale
    y = X @ rng.uniform(-3, 3, d) + rng.uniform(-5, 5) + rng.normal(0, noise, n)
    hit = rng.choice(n, bad, replace=False)
    y[hit] += size * (1 + rng.random(bad))
    return {"_name": name, "X": X.round(3).tolist(), "y": y.round(3).tolist(), "delta": delta}


def cases():
    return [
        {"_name": "an exact line and one broken row", "X": [[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]],
         "y": [1.0, 3.0, 5.0, 7.0, 9.0, 111.0], "delta": 0.5},
        case("no outliers: ordinary least squares", 2, 30, 2, 50.0, 0, 0),
        case("10% broken upward", 3, 60, 3, 0.5, 6, 40),
        case("almost half broken: slow to converge", 8, 60, 2, 0.1, 28, 200, noise=0.5),
        case("features on a large scale", 5, 200, 4, 1.0, 20, 1000, scale=50.0),
    ]


def build():
    return Problem(slug="huber_fit", title="Fit through broken sensors", difficulty="medium",
                   summary="Minimize the Huber loss with iteratively reweighted least squares.",
                   params=["X", "y", "delta"], reference=reference, functional_cases=cases, atol=1e-3, rtol=1e-5)
