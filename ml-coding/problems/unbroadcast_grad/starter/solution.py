import numpy as np
from numpy.typing import ArrayLike, NDArray


def solve(grad: ArrayLike, shape: list[int]) -> NDArray[np.float64]:
    """Recover a bias gradient by summing over the axes that expanded."""
    raise NotImplementedError
