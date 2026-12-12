import numpy as np
from numpy.typing import NDArray


def solve(
    ratings: list[list[float]],
    P: list[list[float]],
    Q: list[list[float]],
    lr: float,
    lam: float,
    epochs: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Run SGD on the observed (user, item, rating) triples; return (P, Q, rmse)."""
    raise NotImplementedError
