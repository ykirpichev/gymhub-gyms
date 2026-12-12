import numpy as np
from numpy.typing import ArrayLike, NDArray


def solve(cond: ArrayLike, uncond: ArrayLike | None, w: float) -> NDArray[np.float64]:
    """Return uncond + w * (cond - uncond). uncond=None splits a stacked batch on axis 0."""
    raise NotImplementedError
