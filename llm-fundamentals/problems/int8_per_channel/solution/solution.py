import numpy as np


def solve(w: list[list[float]]) -> list[list[list[int]] | list[float] | float]:
    w = np.asarray(w, dtype=float)
    amax = np.abs(w).max(axis=1)
    scale = np.where(amax > 0, amax / 127.0, 1.0)
    q = np.clip(np.round(w / scale[:, None]), -127, 127).astype(int)
    err = float(np.abs(w - q * scale[:, None]).max())
    return [q.tolist(), scale.tolist(), err]
