import numpy as np
from numpy.typing import NDArray


def solve(x: list[list[float]], mask: list[list[bool]]) -> NDArray[np.float64]:
    """Return the log-sum-exp of each row over the unmasked entries; fully masked rows give -inf."""
    pass
