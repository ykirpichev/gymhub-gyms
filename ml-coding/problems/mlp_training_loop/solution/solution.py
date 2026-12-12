import numpy as np


def solve(
    X: list[list[float]],
    y: list[int],
    W1: list[list[float]],
    b1: list[float],
    W2: list[list[float]],
    b2: list[float],
    lr: float,
    steps: int,
) -> list[float | list[float]]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    W1, b1, W2, b2 = (np.asarray(p, dtype=float).copy() for p in (W1, b1, W2, b2))
    n = len(y)
    Y = np.zeros((n, W2.shape[1]))
    Y[np.arange(n), y] = 1.0

    def forward():
        A = np.tanh(X @ W1 + b1)
        Z = A @ W2 + b2
        return A, Z

    losses = []
    for _ in range(steps):
        A, Z = forward()
        Z = Z - Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(axis=1, keepdims=True)
        losses.append(float(-np.log(P[np.arange(n), y]).mean()))
        dZ2 = (P - Y) / n
        gW2, gb2 = A.T @ dZ2, dZ2.sum(axis=0)
        dZ1 = (dZ2 @ W2.T) * (1 - A ** 2)
        gW1, gb1 = X.T @ dZ1, dZ1.sum(axis=0)
        W1 -= lr * gW1
        b1 -= lr * gb1
        W2 -= lr * gW2
        b2 -= lr * gb2
    _, Z = forward()
    acc = float((Z.argmax(axis=1) == y).mean())
    return [losses, acc]
