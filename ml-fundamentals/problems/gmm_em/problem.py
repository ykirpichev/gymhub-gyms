import numpy as np

from gymkit.spec import Problem


def reference(X, weights, means, variances, steps, floor):
    X = np.asarray(X, float)
    weights, means, variances = (np.asarray(a, float) for a in (weights, means, variances))
    history = []
    for _ in range(steps):
        gap = X[:, None, :] - means[None]
        log_joint = np.log(weights) - 0.5 * (np.log(2 * np.pi * variances) + gap ** 2 / variances).sum(axis=2)
        top = log_joint.max(axis=1, keepdims=True)
        log_total = top + np.log(np.exp(log_joint - top).sum(axis=1, keepdims=True))
        history.append(float(log_total.mean()))
        r = np.exp(log_joint - log_total)
        size = r.sum(axis=0)
        weights = size / len(X)
        means = r.T @ X / size[:, None]
        gap = X[:, None, :] - means[None]
        variances = (r[:, :, None] * gap ** 2).sum(axis=0) / size[:, None] + floor
    return [weights.tolist(), means.tolist(), variances.tolist(), history]


def case(name, seed, n, k, d, steps, spread=4.0, far=0, floor=1e-6):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(k, d)) * spread
    scale = rng.uniform(0.3, 1.5, (k, d))
    z = rng.choice(k, n, p=rng.dirichlet([3] * k))
    X = centers[z] + rng.normal(size=(n, d)) * scale[z]
    if far:
        X[:far] += 400
    start = centers + rng.normal(size=(k, d))
    return {"_name": name, "X": X.round(3).tolist(), "weights": [1 / k] * k, "means": start.round(3).tolist(),
            "variances": [[1.0] * d for _ in range(k)], "steps": steps, "floor": floor}


def cases():
    return [
        {"_name": "one step on four points", "X": [[0.0], [1.0], [4.0], [5.0]], "weights": [0.5, 0.5],
         "means": [[0.0], [5.0]], "variances": [[1.0], [1.0]], "steps": 1, "floor": 0.0},
        case("two clusters in the plane", 1, 60, 2, 2, 10),
        case("points 400 units away", 2, 50, 3, 2, 8, far=3),
        case("overlapping clusters", 3, 300, 3, 4, 30, spread=1.0),
        case("a large variance floor", 4, 80, 2, 3, 5, floor=0.5),
        case("5,000 points, eight components", 5, 5000, 8, 5, 15),
    ]


def build():
    return Problem(slug="gmm_em", title="Fit a Gaussian mixture", difficulty="hard",
                   summary="EM for a diagonal Gaussian mixture in log space.",
                   params=["X", "weights", "means", "variances", "steps", "floor"], reference=reference,
                   functional_cases=cases, atol=1e-5, rtol=1e-4)
