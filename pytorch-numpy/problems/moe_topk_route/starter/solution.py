import numpy as np
from numpy.typing import NDArray


def solve(
    router_logits: list[list[float]],
    expert_outputs: list[list[list[float]]],
    k: int,
) -> tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.float64], NDArray[np.intp]]:
    """Logits (T, E), outputs (E, T, D). Return output (T, D), experts and gates (T, k), load (E,)."""
    raise NotImplementedError
