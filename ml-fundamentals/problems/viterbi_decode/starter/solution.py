import numpy as np


def solve(
    start: list[float],
    move: list[list[float]],
    emit: list[list[float]],
    seen: list[int],
) -> list[list[int] | float]:
    """Return [path, log_prob]."""
    raise NotImplementedError
