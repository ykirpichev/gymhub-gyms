import numpy as np
from numpy.typing import NDArray


def solve(x: NDArray[np.float64], window: int, step: int) -> tuple[NDArray[np.number], NDArray[np.float64]]:
    """Return a view (number of full windows, window) and one float64 mean per row."""
    raise NotImplementedError
