import numpy as np
from numpy.typing import ArrayLike, NDArray


def solve(
    q: ArrayLike,
    k: ArrayLike,
    v: ArrayLike,
    mask: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (output, weights) for softmax(q k^T / sqrt(d_k) + mask) v; mask True = may attend."""
    raise NotImplementedError
