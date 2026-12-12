import numpy as np
from numpy.typing import ArrayLike, NDArray


def solve(q: ArrayLike, k: ArrayLike, v: ArrayLike) -> NDArray[np.float64]:
    """q, k, v each have shape (B, T, H, D). Return float64 output in that same layout."""
    raise NotImplementedError
