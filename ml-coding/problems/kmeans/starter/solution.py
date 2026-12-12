import numpy as np
from numpy.typing import NDArray


def solve(
    X: list[list[float]],
    centroids: list[list[float]],
    max_iter: int,
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Run Lloyd's algorithm. Return (centroids, labels)."""
    raise NotImplementedError
