import numpy as np
from numpy.typing import ArrayLike, NDArray


def solve(q: ArrayLike, k: ArrayLike, v: ArrayLike) -> NDArray[np.float64]:
    query = np.asarray(q, dtype=np.float64)
    key = np.asarray(k, dtype=np.float64)
    value = np.asarray(v, dtype=np.float64)
    s = np.einsum("bihd,bjhd->bhij", query, key) / np.sqrt(query.shape[-1])
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s)
    p = p / p.sum(-1, keepdims=True)
    return np.einsum("bhij,bjhd->bihd", p, value)
