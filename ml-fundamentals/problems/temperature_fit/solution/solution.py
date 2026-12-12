import numpy as np


def solve(logits: list[list[float]], labels: list[int], temps: list[float]) -> list[float]:
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels)
    best = None
    for t in temps:
        s = z / t
        s = s - s.max(axis=1, keepdims=True)
        logp = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
        nll = float(-logp[np.arange(len(y)), y].mean())
        if best is None or nll < best[1]:
            best = [t, nll]
    return best
