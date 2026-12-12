import numpy as np
from numpy.typing import NDArray


def solve(logits: list[list[float]], targets: list[int]) -> tuple[NDArray[np.float64], float]:
    """Logits (N, C), targets (N,). Return N target log-probabilities and a scalar mean loss."""
    raise NotImplementedError
