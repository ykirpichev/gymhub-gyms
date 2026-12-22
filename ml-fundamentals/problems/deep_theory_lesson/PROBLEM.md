# Architecture is an assumption

```python
import numpy as np

rng = np.random.default_rng(0)
layers = [rng.normal(0, 0.5 / np.sqrt(64), (64, 64)) for _ in range(50)]

plain = residual = np.ones(64)                         # gradients arriving at the last layer
for W in reversed(layers):
    plain = W.T @ plain
    residual = residual + W.T @ residual               # the block is x + W x
print(f"after 50 layers: plain {np.linalg.norm(plain):.1e}, residual {np.linalg.norm(residual):.1e}")
```

The program prints `after 50 layers: plain 3.6e-15, residual 2.1e+03`.

A residual block computes `x + F(x)`. Its Jacobian is the identity plus something, so part of the gradient reaches every layer unchanged. A plain stack multiplies 50 matrices, and the product vanishes or explodes. (Here the residual gradient grows instead, which is why real blocks also normalize.)

An architecture is a guess about the data, its **inductive bias**:

- A **CNN** assumes that nearby pixels belong together and that a pattern means the same everywhere. It learns from little data.
- An **RNN** assumes that a fixed-size state can summarize the past. Its gradient passes through the same matrix at every step; the LSTM adds a gated memory that is changed by addition.
- A **transformer** assumes almost nothing: any token can look at any other, and position has to be added. It needs more data or pretraining, and then wins.

A CNN unit sees only its **receptive field**. Each layer adds `(kernel − 1) · dilation · jump` input pixels, where the *jump* is the distance in input pixels between neighbouring units, the product of all strides so far. An object larger than the receptive field can't be recognized as a whole.
