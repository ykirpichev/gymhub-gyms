import numpy as np
from numpy.typing import NDArray


def solve(
    x: list[list[float]],
    gamma: list[float],
    beta: list[float],
    dy: list[list[float]],
    eps: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return (y, dx, dgamma, dbeta) for layer norm over the last axis."""
    pass
