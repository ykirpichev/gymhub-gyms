import numpy as np
from numpy.typing import NDArray


def solve(
    x: list[list[float]],
    W: list[list[float]],
    b: list[float],
    A: list[list[float]],
    B: list[list[float]],
    alpha: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, int]:
    """Return (y, W_merged, lora_params, full_params) for a LoRA-adapted linear layer; ValueError on bad shapes."""
    raise NotImplementedError
