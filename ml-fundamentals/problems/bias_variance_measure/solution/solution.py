import numpy as np


def solve(preds: list[list[float]], truth: list[float]) -> list[float]:
    p = np.asarray(preds, dtype=float)
    t = np.asarray(truth, dtype=float)
    mean = p.mean(axis=0)
    bias2 = float(((mean - t) ** 2).mean())
    var = float(((p - mean) ** 2).mean())
    return [bias2, var]
