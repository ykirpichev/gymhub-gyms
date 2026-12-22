import numpy as np

from gymkit.spec import Problem


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def reference(X, y, X_val, y_val, classes, epochs, batch, lr, decay):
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


def case(name, seed, n, n_val, d, classes, epochs, batch, lr, decay, constant=False, spread=1.5):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(classes, d)) * spread
    y, y_val = rng.integers(0, classes, n), rng.integers(0, classes, n_val)
    scale, shift = rng.uniform(0.5, 20, d), rng.uniform(-50, 50, d)
    X = (centers[y] + rng.normal(size=(n, d))) * scale + shift
    V = (centers[y_val] + rng.normal(size=(n_val, d))) * scale + shift
    if constant:
        X[:, 0] = V[:, 0] = 7.0
    return {"_name": name, "X": X.round(3).tolist(), "y": y.tolist(), "X_val": V.round(3).tolist(), "y_val": y_val.tolist(),
            "classes": classes, "epochs": epochs, "batch": batch, "lr": lr, "decay": decay}


def cases():
    return [
        case("one full batch, one epoch", 1, 8, 6, 2, 2, 1, 8, 0.1, 0.0),
        case("batches that divide the rows", 2, 24, 10, 3, 3, 3, 8, 0.05, 0.0),
        case("a short last batch", 3, 22, 10, 3, 3, 4, 8, 0.05, 0.0),
        case("weight decay", 4, 30, 12, 3, 3, 5, 10, 0.05, 0.1),
        case("a constant column", 5, 30, 12, 4, 2, 5, 7, 0.05, 0.01, constant=True),
        case("validation loss rises again: keep the best epoch", 13, 20, 15, 8, 3, 40, 6, 0.02, 0.0, spread=0.6),
    ]


def build():
    return Problem(slug="repair_training_loop", title="Repair a training loop", difficulty="hard",
                   summary="Find six quiet bugs in a mini-batch training loop.",
                   params=["X", "y", "X_val", "y_val", "classes", "epochs", "batch", "lr", "decay"], reference=reference,
                   functional_cases=cases, atol=1e-6, rtol=1e-5)
