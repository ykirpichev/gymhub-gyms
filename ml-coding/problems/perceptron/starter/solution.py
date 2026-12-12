import numpy as np
from numpy.typing import NDArray


def solve(
    X: list[list[float]],
    y: list[int],
    epochs: int,
) -> tuple[NDArray[np.float64], float, int]:
    """Train an online perceptron; return (w, b, n_updates)."""
    raise NotImplementedError
