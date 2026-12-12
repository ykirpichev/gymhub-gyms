import numpy as np


def solve(
    q: list[list[float]],
    d: list[list[float]],
    tau: float,
    logq: list[float] | None,
) -> float:
    queries = np.asarray(q, dtype=float)
    documents = np.asarray(d, dtype=float)
    s = queries @ documents.T / tau
    if logq is not None:
        s = s - np.asarray(logq, dtype=float)[None, :]
    m = s.max(axis=1, keepdims=True)
    shifted = s - m
    return float((np.log(np.exp(shifted).sum(axis=1)) - np.diag(shifted)).mean())
