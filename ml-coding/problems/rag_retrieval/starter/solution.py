import numpy as np
from numpy.typing import NDArray


def solve(
    queries: list[list[float]],
    docs: list[list[float]],
    k: int,
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Return (indices, scores), each Q x min(k, N): top documents per query by cosine similarity, ties by lower index."""
    raise NotImplementedError
