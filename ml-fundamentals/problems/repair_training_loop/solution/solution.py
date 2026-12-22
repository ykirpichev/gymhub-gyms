import numpy as np


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def solve(X, y, X_val, y_val, classes, epochs, batch, lr, decay):
    X, y = np.asarray(X, float), np.asarray(y)
    X_val, y_val = np.asarray(X_val, float), np.asarray(y_val)

    mean, std = X.mean(axis=0), X.std(axis=0)
    std = np.where(std == 0, 1, std)
    X, X_val = (X - mean) / std, (X_val - mean) / std

    n, d = X.shape
    W, b = np.zeros((d, classes)), np.zeros(classes)
    vW, vb = np.zeros_like(W), np.zeros_like(b)
    losses, best = [], None
    for epoch in range(epochs):
        for start in range(0, n, batch):
            xb, yb = X[start:start + batch], y[start:start + batch]
            error = np.exp(log_softmax(xb @ W + b))
            error[np.arange(len(yb)), yb] -= 1
            vW = 0.9 * vW + xb.T @ error / len(yb) + decay * W
            vb = 0.9 * vb + error.mean(axis=0)
            W = W - lr * vW
            b = b - lr * vb
        loss = float(-log_softmax(X_val @ W + b)[np.arange(len(y_val)), y_val].mean())
        if not losses or loss < min(losses):
            best = (W, b)
        losses.append(loss)
    return [best[0].tolist(), best[1].tolist(), losses]
