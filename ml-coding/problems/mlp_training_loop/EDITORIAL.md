#### Approach

The loop is forward, loss, backward, update, with the loss recorded **before** the update (that is what a training log
shows). The backward pass is four lines once you know `dlogits = (P − Y) / N`: the softmax-cross-entropy gradient
with the mean's `1/N` folded in. `tanh'` is `1 − A²`, reusing the saved activation.

#### Checking it

- The first loss of a zero-initialized model is exactly `ln C`.
- Check the loss on a deliberately wrong prediction with logits `[1000, -1000]`. Its target-class loss should be about 2000. A rising loss can also mean the learning rate is too high.
- With `steps = 0` the function returns no losses and the accuracy of the initial parameters, which tests the
  tie-breaking of `argmax` (NumPy returns the first maximum).

A gradient check on one step (perturb one weight, recompute the loss) confirms the four gradient formulas in a few
lines and is worth doing before you trust any curve.

**Interview focus:** the order of the loop, the gradient of softmax cross-entropy, and the sanity checks.

#### Worked solution

```python
import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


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
    features = np.asarray(X, dtype=float)
    targets = np.asarray(y)
    hidden_w, hidden_b, output_w, output_b = (np.asarray(p, dtype=float).copy() for p in (W1, b1, W2, b2))
    n = len(targets)
    Y = np.zeros((n, output_w.shape[1]))
    Y[np.arange(n), targets] = 1.0

    def forward() -> tuple[FloatArray, FloatArray]:
        A = np.tanh(features @ hidden_w + hidden_b)
        Z = A @ output_w + output_b
        return A, Z

    losses = []
    for _ in range(steps):
        A, Z = forward()
        Z = Z - Z.max(axis=1, keepdims=True)
        log_probs = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
        losses.append(float(-log_probs[np.arange(n), targets].mean()))
        P = np.exp(log_probs)
        dZ2 = (P - Y) / n
        gW2, gb2 = A.T @ dZ2, dZ2.sum(axis=0)
        dZ1 = (dZ2 @ output_w.T) * (1 - A ** 2)
        gW1, gb1 = features.T @ dZ1, dZ1.sum(axis=0)
        hidden_w -= lr * gW1
        hidden_b -= lr * gb1
        output_w -= lr * gW2
        output_b -= lr * gb2
    _, Z = forward()
    acc = float((Z.argmax(axis=1) == targets).mean())
    return [losses, acc]
```
