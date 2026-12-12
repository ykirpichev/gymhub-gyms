import numpy as np
from numpy.typing import NDArray


def solve(
    sequences: list[list[int]],
    pad_id: int = 0,
    max_len: int | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.bool_], list[int]]:
    """Return (ids, mask, lengths): right-padded int64 ids, a boolean mask, and per-row lengths."""
    raise NotImplementedError
