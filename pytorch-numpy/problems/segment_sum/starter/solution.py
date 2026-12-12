import numpy as np
from numpy.typing import NDArray


def solve(
    values: list[list[float]],
    segment_ids: list[int],
    num_segments: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Values (N, D), IDs (N,). Return sums and means of shape (num_segments, D)."""
    raise NotImplementedError
