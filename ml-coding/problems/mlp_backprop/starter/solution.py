import numpy as np
from numpy.typing import NDArray


def solve(
    X: list[list[float]],
    y: list[int],
    W1: list[list[float]],
    b1: list[float],
    W2: list[list[float]],
    b2: list[float],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return (loss, dW1, db1, dW2, db2) for a ReLU MLP with softmax cross-entropy."""
    raise NotImplementedError
