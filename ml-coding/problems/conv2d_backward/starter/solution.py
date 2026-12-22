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
    """Return the gradients of the loss with respect to x, weight and bias."""
    raise NotImplementedError
