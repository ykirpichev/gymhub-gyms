import numpy as np
from numpy.typing import NDArray


def solve(
    Q: list[list[float]],
    K: list[list[float]],
    V: list[list[float]],
    block: int,
    causal: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (out, lse) computed block by block with an online softmax."""
    pass
