import numpy as np


def solve(
    X: list[list[float]],
    weights: list[float],
    means: list[list[float]],
    variances: list[list[float]],
    steps: int,
    floor: float,
) -> list[list[float] | list[list[float]]]:
    """Return [weights, means, variances, history]."""
    raise NotImplementedError
