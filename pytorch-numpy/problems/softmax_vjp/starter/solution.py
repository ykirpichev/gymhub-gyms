import numpy as np
from numpy.typing import NDArray


def solve(
    x: list[list[float]],
    g: list[list[float]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """x and g have shape (N, C). Return probabilities and input gradients, both (N, C)."""
    raise NotImplementedError
