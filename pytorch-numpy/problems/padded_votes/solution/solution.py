import numpy as np

def solve(labels: list[list[int]], weights: list[list[float]], k: int) -> list[list[float]]:
    ids = np.asarray(labels, dtype=np.int64)
    w = np.asarray(weights, dtype=float)
    row, col = np.nonzero(ids >= 0)
    keys = row * k + ids[row, col]
    sums = np.bincount(keys, weights=w[row, col], minlength=len(ids) * k)
    return sums.reshape(len(ids), k).tolist()
