import numpy as np
from numpy.typing import NDArray


def solve(
    policy_chosen: list[float],
    policy_rejected: list[float],
    ref_chosen: list[float],
    ref_rejected: list[float],
    beta: float,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64], float]:
    """Return (loss, chosen_rewards, rejected_rewards, accuracy) for DPO; ValueError on bad shapes or beta."""
    raise NotImplementedError
