import numpy as np
from numpy.typing import NDArray


def solve(
    X: list[list[float]],
    y: list[int],
    lam: float,
    lr: float,
    steps: int,
) -> tuple[NDArray[np.float64], float, float]:
    """Train a linear SVM by subgradient descent; return (w, b, objective)."""
    raise NotImplementedError
