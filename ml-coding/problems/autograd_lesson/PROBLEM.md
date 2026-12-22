# Lesson: gradients by machine

Reverse mode records each operation on a tape, then walks the tape backwards. The whole idea fits in one program:

```python
import numpy as np

tape = []

class Var:
    def __init__(self, data):
        self.data, self.grad = np.asarray(data, float), 0.0

def mul(a, b):
    out = Var(a.data * b.data)
    def back():
        a.grad = a.grad + out.grad * b.data
        b.grad = b.grad + out.grad * a.data
    tape.append(back)
    return out

def add(a, b):
    out = Var(a.data + b.data)
    def back():
        a.grad = a.grad + out.grad
        b.grad = b.grad + out.grad
    tape.append(back)
    return out

def loss_of(value):
    x = Var(value)
    return x, add(mul(x, x), x)        # x * x + x

x, loss = loss_of(3.0)
loss.grad = 1.0
for back in reversed(tape):
    back()
h = 1e-5
numeric = (loss_of(3.0 + h)[1].data - loss_of(3.0 - h)[1].data) / (2 * h)
print("tape:", x.grad, " central difference:", round(float(numeric), 6))
```

The program prints `tape: 7.0  central difference: 7.0`.

`x` is used three times, and the three contributions 3, 3 and 1 **add up**. Assigning instead of adding is the classic bug: the code runs and the gradient is wrong.

##### Local rules

`g` is the gradient of the output. Each rule returns a gradient with the shape of the input.

| Operation | Contribution to each input |
|---|---|
| `z = x * y` | `gx += g * y`, `gy += g * x` |
| `z = x / y` | `gx += g / y`, `gy += -g * x / y**2` |
| `z = tanh(x)` | `gx += g * (1 - z**2)` |
| `z = exp(x)`, `z = log(x)` | `gx += g * z`, `gx += g / x` |
| `Z = X @ W` | `gX += G @ W.T`, `gW += X.T @ G` |
| `Z = X.sum(axis)` | `gX +=` `g` stretched back over `axis` |

**Broadcasting runs backwards as a sum.** A bias of shape `(H,)` added to an `(N, H)` batch is used `N` times, so its gradient is the sum over the batch. In general, sum over the axes that were added or stretched.

##### LayerNorm

Every output depends on the whole row through its mean and standard deviation. With $\hat x = (x - \mu)/\sigma$, $y = \gamma\hat x + \beta$ and upstream gradient $g$:

$$\frac{\partial L}{\partial x} = \frac{1}{\sigma}\left(g\gamma - \operatorname{mean}(g\gamma) - \hat x \cdot \operatorname{mean}(g\gamma \cdot \hat x)\right)$$

The two subtracted terms are the paths through $\mu$ and $\sigma$.

##### Checking a gradient

Compare with a central difference in float64, using `h` near `1e-5`. A relative error around `1e-7` is good, and `1e-2` is a bug. Stay away from kinks: at `x = 0` the difference for ReLU gives 0.5, whatever your convention is.

##### The optimizer step

| Optimizer | Update |
|---|---|
| Momentum | `v = mu * v + g`, `w -= lr * v` |
| Adam | `m = b1 * m + (1 - b1) * g`, `v = b2 * v + (1 - b2) * g**2`, `w -= lr * m̂ / (sqrt(v̂) + eps)` |
| AdamW | Adam, plus `w -= lr * wd * w` outside `m` and `v` |

`m̂ = m / (1 - b1**t)` and `v̂ = v / (1 - b2**t)` correct for starting at 0. As a result, the first Adam step moves a parameter by about `lr`, whether its gradient is 0.01 or 100. L2 regularization added to the gradient would be divided by `sqrt(v̂)` as well, which is why AdamW keeps the decay separate.

Warmup keeps early steps small while `v` is still noisy. Clipping by the global norm shortens the update without turning it. Clipping each tensor on its own would turn it.
