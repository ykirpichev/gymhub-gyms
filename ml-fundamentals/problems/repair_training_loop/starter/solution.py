import numpy as np


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def solve(
    X: list[list[float]],
    y: list[int],
    X_val: list[list[float]],
    y_val: list[int],
    classes: int,
    epochs: int,
    batch: int,
    lr: float,
    decay: float,
) -> list[list[list[float]] | list[float]]:
    X, y = np.asarray(X, float), np.asarray(y)
    X_val, y_val = np.asarray(X_val, float), np.asarray(y_val)

    mean, std = X.mean(axis=0), X.std(axis=0)
    X = (X - mean) / np.where(std == 0, 1, std)
    X_val = (X_val - X_val.mean(axis=0)) / np.where(std == 0, 1, X_val.std(axis=0) + 1e-12)

    n, d = X.shape
    W, b = np.zeros((d, classes)), np.zeros(classes)
    losses, best = [], None
    for epoch in range(epochs):
        vW, vb = np.zeros_like(W), np.zeros_like(b)
        for start in range(0, n - batch + 1, batch):
            xb, yb = X[start:start + batch], y[start:start + batch]
            error = np.exp(log_softmax(xb @ W + b))
            error[np.arange(len(yb)), yb] -= 1
            gW = xb.T @ error / batch + decay * W
            gb = error.sum(axis=0) / batch + decay * b
            vW = 0.9 * vW + gW
            vb = 0.9 * vb + gb
            W -= lr * vW
            b -= lr * vb
        loss = -log_softmax(X_val @ W + b)[np.arange(len(y_val)), y_val].mean()
        losses.append(float(loss))
        if loss <= min(losses):
            best = (W, b)
    return [best[0].tolist(), best[1].tolist(), losses]
