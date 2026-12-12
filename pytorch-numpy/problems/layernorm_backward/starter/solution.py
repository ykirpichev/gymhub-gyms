import numpy as np
from numpy.typing import NDArray


def solve(
    x: list[list[float]],
    gamma: list[float],
    beta: list[float],
    dy: list[list[float]],
    eps: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """x and dy are (N, D). Return y, dx of shape (N, D) and dgamma, dbeta of shape (D,)."""
    raise NotImplementedError
