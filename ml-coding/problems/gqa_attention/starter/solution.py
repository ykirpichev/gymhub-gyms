import numpy as np
from numpy.typing import ArrayLike, NDArray


def solve(q: ArrayLike, k: ArrayLike, v: ArrayLike) -> NDArray[np.float64]:
    """Map several query heads to one key/value head while preserving causality."""
    raise NotImplementedError
