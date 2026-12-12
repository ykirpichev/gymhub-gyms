import numpy as np
from numpy.typing import NDArray


def solve(
    X: list[list[float]],
    y: list[float],
    F: list[float],
    learning_rate: float,
) -> tuple[int, float, float, float, NDArray[np.float64]]:
    """Fit a stump to y - F; return (feature, threshold, left_value, right_value, F_new)."""
    raise NotImplementedError
