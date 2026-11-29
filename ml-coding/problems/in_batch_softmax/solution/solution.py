import numpy as np


def solve(q, d, tau, logq):
    q = np.asarray(q, dtype=float)
    d = np.asarray(d, dtype=float)
    s = q @ d.T / tau
    if logq is not None:
        s = s - np.asarray(logq, dtype=float)[None, :]
    m = s.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(s - m).sum(axis=1))
    return float((lse - np.diag(s)).mean())
