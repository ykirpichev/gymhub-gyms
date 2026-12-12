import numpy as np
from numpy.typing import NDArray


def solve(
    X: list[list[float]],
    y: list[float],
    lr: float,
    steps: int,
) -> tuple[NDArray[np.float64], float, list[float]]:
    """Return (w, b, losses) after `steps` full-batch gradient-descent steps on the MSE, starting from zeros."""
    raise NotImplementedError
