import numpy as np

from gymkit.spec import Problem


def reference(X, y, l2):
    A = np.column_stack([np.asarray(X, float), np.ones(len(y))])
    y = np.asarray(y, float)
    penalty = np.full(A.shape[1], float(l2))
    penalty[-1] = 0.0

    def loss(theta):
        z = A @ theta
        return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * np.sum(penalty * theta ** 2)

    theta = np.zeros(A.shape[1])
    current = loss(theta)
    for _ in range(200):
        p = 1 / (1 + np.exp(-np.clip(A @ theta, -500, 500)))
        gradient = A.T @ (p - y) + penalty * theta
        hessian = (A * (p * (1 - p))[:, None]).T @ A + np.diag(penalty)
        step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        t = 1.0
        while t > 1e-12 and loss(theta - t * step) > current:
            t /= 2
        if t <= 1e-12:
            break
        theta = theta - t * step
        new = loss(theta)
        if np.max(np.abs(t * step)) <= 1e-11 * (1 + np.max(np.abs(theta))):
            break
        current = new
    return theta.tolist()


def case(name, seed, n, scales, l2, strength=1.0, shift=0.0, positives=None):
    rng = np.random.default_rng(seed)
    scales = np.asarray(scales, float)
    raw = rng.normal(size=(n, len(scales)))
    z = strength * raw @ rng.uniform(-2, 2, len(scales)) + shift
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    if positives:
        y = np.zeros(n, int)
        y[np.argsort(-z)[:positives]] = 1
    return {"_name": name, "X": (raw * scales).round(4).tolist(), "y": y.tolist(), "l2": l2}


def cases():
    return [
        case("two features", 1, 40, [1, 1], 1.0),
        {"_name": "perfectly separable", "X": [[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]], "y": [0, 0, 0, 1, 1, 1], "l2": 0.01},
        case("months, dollars and a rate", 3, 200, [12, 900, 0.05], 0.1),
        case("rare positives far from the origin", 4, 400, [5, 2, 1], 0.5, shift=-3.0),
        case("separable, wide scales, weak penalty", 7, 60, [30, 0.5], 0.001, positives=20),
        {"_name": "a few huge values: the full Newton step overshoots",
         "X": [[0.1, 30.1, -9.6], [-2.0, 26.9, 11.0], [-0.4, -41.0, -2.7], [0.2, -0.4, 2.8], [0.6, -79.1, 3.3],
               [-2.6, 280.7, 3.5], [2.0, 3.7, -0.1], [0.8, 407.2, -0.5], [-9.7, -45.6, -78.8], [4.1, 140.2, 1.6],
               [117.8, -0.4, -0.6], [3.1, 3.3, 12.7], [-2.1, 0.7, 3.1], [0.4, 2.5, 2.6], [195.3, 889.4, -52.0]],
         "y": [1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1], "l2": 0.01},
        case("2,000 rows, 20 features", 6, 2000, [1] * 20, 1.0, strength=0.7),
    ]


def build():
    return Problem(slug="logistic_newton", title="Fit a churn model in ten steps", difficulty="hard",
                   summary="L2-regularized logistic regression with Newton's method and step halving.",
                   params=["X", "y", "l2"], reference=reference, functional_cases=cases, atol=1e-4, rtol=1e-4)
