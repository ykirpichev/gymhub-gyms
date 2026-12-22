import numpy as np


def solve(X, y, X_test, y_test, V, widths, ridge):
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
