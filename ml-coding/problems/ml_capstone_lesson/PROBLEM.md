# Lesson: building something bigger than one function

ML code fails quietly: a transposed head or a missing shift still gives a falling loss curve. In a take-home, showing that your code is right counts as much as the code. This program runs three checks that need no reference implementation.

```python
import numpy as np

rng = np.random.default_rng(0)
N, D, C = 8, 16, 10
X, y = rng.normal(size=(N, D)), rng.integers(0, C, N)
W = np.zeros((D, C))

def loss_and_grad(W):
    z = X @ W
    z = z - z.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    p = np.exp(log_p)
    p[np.arange(N), y] -= 1
    return -log_p[np.arange(N), y].mean(), X.T @ p / N

loss, grad = loss_and_grad(W)
print("untrained:", round(loss, 4), " ln C:", round(np.log(C), 4))

r = rng.normal(size=W.shape)
h = 1e-5
numeric = (loss_and_grad(W + h * r)[0] - loss_and_grad(W - h * r)[0]) / (2 * h)
print("directional check:", np.isclose(numeric, (grad * r).sum()))

for step in range(500):
    W -= 0.5 * loss_and_grad(W)[1]
print("8 examples memorized:", loss_and_grad(W)[0] < 0.02)
```

The program prints:

```text
untrained: 2.3026  ln C: 2.3026
directional check: True
8 examples memorized: True
```

1. **Known start.** With no information, the loss over `C` classes is `ln C`. A different number means the loss or the initialization is wrong.
2. **One gradient check for all parameters.** Move every weight along a random direction and compare with the gradient's projection on it.
3. **Overfit one batch.** If 8 examples cannot be memorized, something between the loss and the weights is broken. More data will not help.

Note where a value is recorded. A loss logged before the update belongs to the old weights, so the last logged loss does not describe the weights you export.

##### Build from verified parts

Give each component its own test before you assemble them, so a wrong result points at the wiring. Cases you can work out by hand:

- An output projection of zeros turns a residual block into the identity.
- Causal attention over one token returns that token's value.
- Permuting the batch permutes the output and changes nothing else.

Then load identical weights into an implementation you trust and compare layer by layer in float64. The first layer that differs is where the bug is.

##### Report like an engineer

State the setup with sizes and seeds, what you verified and how, the results, and what you would do next. One page with a list of checks says more than a loss plot.

The exercises below are graded here. The three projects at the end are larger, and you check them yourself against a list.
