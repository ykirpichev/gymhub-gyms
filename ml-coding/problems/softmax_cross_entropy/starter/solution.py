import numpy as np
from numpy.typing import NDArray


def solve(logits: list[list[float]], labels: list[int]) -> tuple[NDArray[np.float64], float]:
    """Return (probs, loss): row-wise softmax (N x C array) and the mean cross-entropy (float).
    Raise ValueError when a label is outside [0, C)."""
    raise NotImplementedError
