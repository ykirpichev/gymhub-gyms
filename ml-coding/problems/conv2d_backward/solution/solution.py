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
