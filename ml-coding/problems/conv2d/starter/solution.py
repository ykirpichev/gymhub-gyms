import numpy as np
from numpy.typing import ArrayLike, NDArray


def solve(
    x: ArrayLike,
    weight: ArrayLike,
    bias: ArrayLike,
    stride: int,
    padding: int,
) -> NDArray[np.float64]:
    """Cross-correlate x (C_in, H, W) with weight and add bias. Return (C_out, H_out, W_out)."""
    raise NotImplementedError
