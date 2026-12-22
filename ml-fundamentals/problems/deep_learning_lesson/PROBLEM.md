# Backpropagation in fifteen lines

```python
import numpy as np

rng = np.random.default_rng(1)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
y = np.array([[0], [1], [1], [0]], float)              # XOR
W1, b1 = rng.normal(size=(2, 8)), np.zeros(8)
W2, b2 = rng.normal(size=(8, 1)), np.zeros(1)

for _ in range(2000):
    h = np.maximum(0, X @ W1 + b1)                     # forward: keep h
    p = 1 / (1 + np.exp(-(h @ W2 + b2)))
    d2 = (p - y) / 4                                   # d loss / d last score
    d1 = d2 @ W2.T * (h > 0)                           # back through W2 and the ReLU
    W2 -= h.T @ d2
    b2 -= d2.sum(axis=0)
    W1 -= X.T @ d1
    b1 -= d1.sum(axis=0)

print(p.ravel().round(2))
```

The program prints `[0. 1. 1. 0.]`.

Without the ReLU the two matrices multiply into one and the network is linear again. The hidden layer learns features in which the classes can be separated.

**Backpropagation** is the chain rule from the loss backward. Each layer receives the gradient of its output, multiplies it by its saved input to get the gradient of its weights, and passes the gradient of its input on. It costs about two forward passes and the memory for the saved activations. An optimizer then uses the gradients; that part isn't backpropagation.

The output layer follows the task: no activation for regression, a sigmoid per label if several can be true, a softmax if exactly one is. A dense layer from `n` to `m` units has `nm + m` parameters.
