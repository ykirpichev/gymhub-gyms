import numpy as np


def solve(samples, votes, y, classes):
    y = np.asarray(y)
    n = len(y)
    counts = np.zeros((n, classes), dtype=int)
    out = []
    for drawn, vote in zip(samples, votes):
        free = np.ones(n, dtype=bool)
        free[drawn] = False
        rows = np.flatnonzero(free)
        counts[rows, np.asarray(vote)[rows]] += 1
        seen = counts.sum(axis=1) > 0
        wrong = counts.argmax(axis=1) != y
        out.append(float(wrong[seen].mean()) if seen.any() else None)
    return out
