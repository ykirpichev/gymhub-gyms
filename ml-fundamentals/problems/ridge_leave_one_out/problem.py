import signal

import numpy as np

from gymkit.spec import Problem


def reference(X, y, lams):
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


def _limited(fn, seconds=10):
    """Fail a case that runs far longer than the intended algorithm needs."""
    def stop(*_):
        raise TimeoutError(f"still running after {seconds} s: look for a better algorithm")
    try:
        old = signal.signal(signal.SIGALRM, stop)
    except (ValueError, AttributeError):  # not the main thread, or no SIGALRM
        return fn()
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def case(name, seed, n, d, lams, offset=0.0, copies=0, noise=1.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)) * rng.uniform(0.3, 3, d) + rng.uniform(-2, 2, d)
    w = rng.normal(size=d) * (rng.random(d) < 0.5)
    y = X @ w + offset + rng.normal(0, noise, n)
    for c in range(copies):
        X = np.column_stack([X, 2 * X[:, c]])
    return {"_name": name, "X": X.round(3).tolist(), "y": y.round(3).tolist(), "lams": lams}


def cases():
    return [
        case("a small table", 1, 12, 3, [0.1, 1.0, 10.0]),
        case("targets far from zero: the intercept is free", 2, 20, 4, [1000.0, 1.0, 30.0], offset=500.0),
        case("more columns than rows", 3, 15, 40, [0.01, 1.0, 100.0], noise=2.0),
        case("dependent columns", 4, 30, 5, [0.5, 5.0, 50.0], copies=3),
        case("3,000 rows and 60 values", 5, 3000, 30, np.geomspace(0.01, 1e5, 60).round(4).tolist(), offset=20.0, noise=20.0),
    ]


def call(module, args):
    return _limited(lambda: module.solve(*args))


def build():
    return Problem(slug="ridge_leave_one_out", title="Tune ridge with leave-one-out", difficulty="hard",
                   summary="Exact leave-one-out error for many penalties from one SVD.", params=["X", "y", "lams"],
                   reference=reference, functional_cases=cases, call=call)
