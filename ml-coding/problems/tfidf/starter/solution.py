import numpy as np
from numpy.typing import NDArray


def solve(docs: list[list[str]]) -> tuple[list[str], NDArray[np.float64]]:
    """Return (vocab, matrix): sorted unique tokens and the N x V L2-normalized TF-IDF matrix."""
    raise NotImplementedError
