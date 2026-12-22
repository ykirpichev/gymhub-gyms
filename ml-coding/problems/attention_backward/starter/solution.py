import numpy as np
from numpy.typing import ArrayLike, NDArray


Floats = NDArray[np.float64]


def solve(
    x: ArrayLike,
    wq: ArrayLike,
    wk: ArrayLike,
    wv: ArrayLike,
    wo: ArrayLike,
    n_heads: int,
    grad_out: ArrayLike,
) -> tuple[Floats, dict[str, Floats]]:
    """Return the attention output and the gradients for x, wq, wk, wv and wo."""
    raise NotImplementedError
