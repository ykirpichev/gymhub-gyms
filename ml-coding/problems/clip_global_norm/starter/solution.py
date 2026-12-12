import numpy as np


Gradient = list["float | Gradient"]


def solve(grads: list[Gradient], max_norm: float) -> list[float | list[Gradient]]:
    """Return [norm, clipped]."""
    raise NotImplementedError
