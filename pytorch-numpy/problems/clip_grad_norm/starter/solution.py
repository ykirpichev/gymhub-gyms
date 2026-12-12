import numpy as np
from numpy.typing import ArrayLike, NDArray


def solve(grads: list[ArrayLike], max_norm: float) -> tuple[list[NDArray[np.float64]], float]:
    """Return (clipped gradients, global norm before clipping)."""
    raise NotImplementedError
