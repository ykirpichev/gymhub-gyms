import numpy as np
from numpy.typing import NDArray


def solve(seq_len: int, d_model: int) -> NDArray[np.float64]:
    if seq_len < 0 or d_model < 1:
        raise ValueError("need seq_len >= 0 and d_model >= 1")
    pos = np.arange(seq_len)[:, None]
    even = np.arange(0, d_model, 2)  # 2i for every pair of channels
    angles = pos / 10000.0 ** (even / d_model)  # (seq_len, ceil(d_model / 2))
    pe = np.empty((seq_len, d_model))
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles[:, : d_model // 2])  # odd d_model: one fewer cos channel
    return pe
