import numpy as np
from numpy.typing import ArrayLike, NDArray


def solve(grad: ArrayLike, shape: list[int]) -> NDArray[np.float64]:
    g = np.asarray(grad, dtype=float)
    shape = tuple(shape)
    extra = g.ndim - len(shape)
    if extra > 0:
        g = g.sum(axis=tuple(range(extra)))
    axes = tuple(i for i, n in enumerate(shape) if n == 1 and g.shape[i] != 1)
    if axes:
        g = g.sum(axis=axes, keepdims=True)
    return g.reshape(shape)
