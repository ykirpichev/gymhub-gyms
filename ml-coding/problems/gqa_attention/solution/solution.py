import numpy as np
from numpy.typing import ArrayLike, NDArray


def solve(q: ArrayLike, k: ArrayLike, v: ArrayLike) -> NDArray[np.float64]:
    queries = np.asarray(q, dtype=float)
    keys = np.asarray(k, dtype=float)
    values = np.asarray(v, dtype=float)
    hq, t, d = queries.shape
    rep = hq // keys.shape[0]
    expanded_keys = np.repeat(keys, rep, axis=0)
    expanded_values = np.repeat(values, rep, axis=0)
    s = queries @ expanded_keys.transpose(0, 2, 1) / np.sqrt(d)
    mask = np.triu(np.ones((t, t), dtype=bool), 1)
    s = np.where(mask, -np.inf, s)
    s = s - s.max(axis=-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=-1, keepdims=True)
    return p @ expanded_values
