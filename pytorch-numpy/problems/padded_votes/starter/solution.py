import numpy as np

def solve(labels: list[list[int]], weights: list[list[float]], k: int) -> list[list[float]]:
    ids = np.asarray(labels, dtype=np.int64)
    w = np.asarray(weights, dtype=float)
    # Build the keys for valid votes and gather the matching weights.
    pass
