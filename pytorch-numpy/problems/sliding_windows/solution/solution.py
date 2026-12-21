import numpy as np
from numpy.typing import NDArray


def solve(x: NDArray[np.float64], window: int, step: int) -> tuple[NDArray[np.number], NDArray[np.float64]]:
    if window < 1 or step < 1:
        raise ValueError("window and step must be >= 1")
    a = np.asarray(x)
    if window > len(a):
        return (np.empty((0, window), dtype=a.dtype), np.empty(0))
    windows = np.lib.stride_tricks.sliding_window_view(a, window)[::step]
    return (windows, windows.mean(axis=1))
