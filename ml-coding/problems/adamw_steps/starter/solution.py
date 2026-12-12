import numpy as np


def solve(
    w: list[float],
    grads: list[list[float]],
    lr: float,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
) -> list[float]:
    """Track two optimizer moments and apply decoupled decay across a gradient sequence."""
    raise NotImplementedError
