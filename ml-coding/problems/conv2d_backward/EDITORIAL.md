#### Approach

Every product in the forward pass pairs one weight with one padded pixel at one output position. The product rule sends `grad_y * pixel` to the weight and `grad_y * weight` to the pixel, and values used many times add up their shares.

Handle one output position for all images and channels at once. `here` is `N × C_out`. Contracting it with the window over images gives a `C_out × C_in × kH × kW` share of `dweight`. Contracting it with the filters over output channels gives an `N × C_in × kH × kW` share of the pixel gradient, added into the window it came from. Neighbouring windows overlap, so this must be `+=`.

#### A solution

```python
import numpy as np
from numpy.typing import ArrayLike, NDArray


Floats = NDArray[np.float64]


def solve(
    x: ArrayLike,
    weight: ArrayLike,
    bias: ArrayLike,
    stride: int,
    padding: int,
    grad_y: ArrayLike,
) -> tuple[Floats, Floats, Floats]:
    x, w, g = np.asarray(x, float), np.asarray(weight, float), np.asarray(grad_y, float)
    height, width = x.shape[2:]
    kh, kw = w.shape[2:]
    pad = (padding, padding)
    x_pad = np.pad(x, ((0, 0), (0, 0), pad, pad))
    dx_pad, dw = np.zeros_like(x_pad), np.zeros_like(w)
    for i in range(g.shape[2]):
        for j in range(g.shape[3]):
            window = np.s_[:, :, i * stride : i * stride + kh, j * stride : j * stride + kw]
            here = g[:, :, i, j]  # N x C_out
            dw += np.tensordot(here, x_pad[window], axes=(0, 0))
            dx_pad[window] += np.tensordot(here, w, axes=(1, 0))
    dx = dx_pad[:, :, padding : padding + height, padding : padding + width]
    return dx, dw, g.sum(axis=(0, 2, 3))
```

#### What it costs

The same multiply-adds as the forward pass for each of `dx` and `dweight`: `N · C_out · C_in · kH · kW · H_out · W_out`. Backward costs about twice forward.

#### Pitfalls

- Cropping with `[padding:-padding]`, which returns nothing when `padding` is 0.
- Inferring `H` from the output size. With stride 2, inputs of height 5 and 6 can give the same `H_out`.
- Averaging over the batch. `grad_y` already contains whatever reduction the loss used.

#### Follow-up answers

- **Transposed convolution.** The `dx` computation: it scatters each output value over a window. Frameworks implement `conv_transpose2d` by calling this backward routine.
- **Checking.** Pick random `grad_y`, define the scalar `(y * grad_y).sum()`, and compare central differences on a few entries. The function is linear in each argument, so the difference is exact up to rounding.
- **Memory.** `x` for `dweight` and the weights for `dx`. The output is not needed, which is why an in-place ReLU after a convolution is safe.
