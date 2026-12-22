# Three checks before a long run

```python
import numpy as np

rng = np.random.default_rng(0)
X, y = rng.normal(size=(32, 5)), rng.integers(0, 4, 32)


def loss_and_grad(W):
    z = X @ W
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    loss = -np.log(p[range(32), y]).mean()
    p[range(32), y] -= 1
    return loss, X.T @ p / 32


W = np.zeros((5, 4))
print("1. first loss", loss_and_grad(W)[0].round(4), "ln 4 =", np.log(4).round(4))

W, eps = rng.normal(size=(5, 4)), 1e-5
up, down = W.copy(), W.copy()
up[2, 1] += eps
down[2, 1] -= eps
numeric = (loss_and_grad(up)[0] - loss_and_grad(down)[0]) / (2 * eps)
print("2. gradient error", abs(numeric - loss_and_grad(W)[1][2, 1]) < 1e-8)

X, y = X[:4], y[:4]
X, y = np.tile(X, (8, 1)), np.tile(y, 8)               # four rows, repeated
for _ in range(500):
    W -= 0.5 * loss_and_grad(W)[1]
print("3. four rows:", loss_and_grad(W)[0] < 0.05)
```

The program prints:

```text
1. first loss 1.3863 ln 4 = 1.3863
2. gradient error True
3. four rows: True
```

1. With zero or tiny weights the first loss of a `C`-class model is `ln C`. Another value means wrong labels, wrong scaling or an initialization that is already confident.
2. Compare one gradient entry with a finite difference. Use double precision.
3. A model that can't memorize four rows has a bug, not a capacity problem.

The bugs these checks miss are quiet. The loss still falls, only less: a mean over the wrong batch size, weight decay on biases, momentum reset every epoch, a "best checkpoint" that is an alias of the live weights. You find them by comparing the loop with its specification, line by line. The next exercise is that review.
