import numpy as np


def solve(X, y, delta):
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
