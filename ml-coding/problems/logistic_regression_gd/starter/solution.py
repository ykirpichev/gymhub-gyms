import numpy as np
from numpy.typing import NDArray


def solve(
    X: list[list[float]],
    y: list[int],
    lr: float,
    steps: int,
    l2: float = 0.0,
    threshold: float = 0.5,
) -> tuple[NDArray[np.float64], float, float, NDArray[np.int64]]:
    """Return (w, b, loss, preds) after `steps` full-batch gradient-descent steps on L2-regularised
    binary cross-entropy. Raise ValueError when a label is not 0 or 1."""
    raise NotImplementedError
