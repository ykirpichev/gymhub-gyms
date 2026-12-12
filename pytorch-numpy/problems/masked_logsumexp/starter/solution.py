import numpy as np
from numpy.typing import NDArray


def solve(x: list[list[float]], mask: list[list[bool]]) -> NDArray[np.float64]:
    """x and mask are (N, C). Return N log-sums, using -inf for fully masked rows."""
    raise NotImplementedError
