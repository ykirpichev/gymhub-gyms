import numpy as np


def solve(X, y, l2):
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
