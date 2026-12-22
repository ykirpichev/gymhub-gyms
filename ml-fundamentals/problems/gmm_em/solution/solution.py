import numpy as np


def solve(X, weights, means, variances, steps, floor):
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
