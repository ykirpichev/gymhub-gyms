import numpy as np
from numpy.typing import NDArray


def solve(
    router_logits: list[list[float]],
    expert_outputs: list[list[list[float]]],
    k: int,
) -> tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.float64], NDArray[np.intp]]:
    """Return (output, experts, gates, load) for top-k routing."""
    pass
