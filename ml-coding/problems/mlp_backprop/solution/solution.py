import numpy as np
from numpy.typing import NDArray


def solve(
    X: list[list[float]],
    y: list[int],
    W1: list[list[float]],
    b1: list[float],
    W2: list[list[float]],
    b2: list[float],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    features = np.asarray(X, dtype=np.float64)
    targets = np.asarray(y, dtype=np.int64)
    hidden_w, hidden_b, output_w, output_b = (np.asarray(a, dtype=np.float64) for a in (W1, b1, W2, b2))
    n = features.shape[0]

    # Forward, keeping what the backward pass needs.
    z1 = features @ hidden_w + hidden_b
    h = np.maximum(z1, 0.0)
    logits = h @ output_w + output_b
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = float(-log_probs[np.arange(n), targets].mean())

    # Backward.
    dlogits = np.exp(log_probs)
    dlogits[np.arange(n), targets] -= 1.0
    dlogits /= n
    dW2 = h.T @ dlogits
    db2 = dlogits.sum(axis=0)
    dh = dlogits @ output_w.T
    dz1 = dh * (z1 > 0)  # ReLU'(0) = 0
    dW1 = features.T @ dz1
    db1 = dz1.sum(axis=0)
    return loss, dW1, db1, dW2, db2
