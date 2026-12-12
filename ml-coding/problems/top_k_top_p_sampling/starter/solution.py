import numpy as np
from numpy.typing import NDArray


def solve(
    logits: list[float],
    temperature: float,
    k: int,
    p: float,
    u: float,
) -> tuple[NDArray[np.float64], int]:
    """Return (probs, token) after temperature, top-k, top-p, and an inverse-CDF draw."""
    raise NotImplementedError
