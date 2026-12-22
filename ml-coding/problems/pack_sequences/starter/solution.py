import numpy as np
from numpy.typing import NDArray


Ints = NDArray[np.int64]


def solve(docs: list[list[int]], seq_len: int, pad_id: int) -> tuple[Ints, Ints, Ints, Ints, NDArray[np.bool_]]:
    """Return (tokens, labels, positions, segments, mask)."""
    raise NotImplementedError
