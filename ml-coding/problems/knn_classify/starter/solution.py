import numpy as np
from numpy.typing import NDArray


def solve(
    X_train: list[list[float]],
    y_train: list[int],
    X_test: list[list[float]],
    k: int,
) -> NDArray[np.int64]:
    """Return an integer array with the majority label of the k nearest training points of each test point."""
    raise NotImplementedError
