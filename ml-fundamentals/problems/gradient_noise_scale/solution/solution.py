import numpy as np


def solve(grads, per_worker):
    G = np.asarray(grads, float)
    trace = float(G.var(axis=0, ddof=1).sum() * per_worker)
    mean = G.mean(axis=0)
    signal = float(mean @ mean) - trace / (len(G) * per_worker)
    return [trace, signal, trace / signal if signal > 0 else None]
