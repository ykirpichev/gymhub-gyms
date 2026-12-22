import numpy as np


def fit_platt(s, y):
    A = np.column_stack([s, np.ones(len(s))])
    penalty = np.array([1e-3, 0.0])

    def loss(t):
        z = A @ t
        return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * np.sum(penalty * t ** 2)

    theta = np.zeros(2)
    for _ in range(200):
        p = 1 / (1 + np.exp(-np.clip(A @ theta, -500, 500)))
        gradient = A.T @ (p - y) + penalty * theta
        hessian = (A * (p * (1 - p))[:, None]).T @ A + np.diag(penalty)
        step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        t = 1.0
        while t > 1e-12 and loss(theta - t * step) > loss(theta):
            t /= 2
        if t <= 1e-12:
            break
        theta = theta - t * step
        if np.max(np.abs(t * step)) < 1e-11:
            break
    return theta


def solve(val_scores, val_labels, test_scores, test_labels, cost_fp, cost_fn, resamples):
    s, y = np.asarray(val_scores, float), np.asarray(val_labels, float)
    t, truth = np.asarray(test_scores, float), np.asarray(test_labels)
    a, b = fit_platt(s, y)

    p = 1 / (1 + np.exp(-np.clip(a * t + b, -500, 500)))
    flag = p >= cost_fp / (cost_fp + cost_fn)
    cost = np.where(flag, cost_fp * (truth == 0), cost_fn * (truth == 1))

    flag_all, flag_none = cost_fp * np.sum(y == 0), cost_fn * np.sum(y == 1)
    baseline = "all" if flag_all < flag_none else "none"
    constant = cost_fp * (truth == 0) if baseline == "all" else cost_fn * (truth == 1)

    saving = constant - cost
    means = np.sort(saving[np.asarray(resamples)].mean(axis=1))
    R = len(means)
    low, high = means[int(np.floor(0.025 * R))], means[int(np.ceil(0.975 * R)) - 1]
    return {
        "a": float(a), "b": float(b), "flagged": int(flag.sum()), "baseline": baseline,
        "saving": float(saving.mean()), "interval": [float(low), float(high)], "ship": bool(low > 0),
    }
