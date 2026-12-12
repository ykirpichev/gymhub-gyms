import math

import numpy as np
from numpy.typing import NDArray


def solve(
    Q: list[list[float]],
    K: list[list[float]],
    V: list[list[float]],
    block: int,
    causal: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    q = np.asarray(Q, dtype=np.float64)
    k = np.asarray(K, dtype=np.float64)
    v = np.asarray(V, dtype=np.float64)
    if q.ndim != 2 or k.ndim != 2 or v.ndim != 2 or q.shape[1] != k.shape[1] or k.shape[0] != v.shape[0]:
        raise ValueError("Q is n x d, K is m x d, V is m x dv")
    if block < 1 or (causal and q.shape[0] != k.shape[0]):
        raise ValueError("bad block or causal shapes")
    n, d = q.shape
    m_keys, dv = v.shape
    scale = 1.0 / math.sqrt(d)
    out = np.zeros((n, dv))
    lse = np.zeros(n)
    for i in range(n):
        m, l, acc = -math.inf, 0.0, np.zeros(dv)
        for start in range(0, m_keys, block):
            stop = min(start + block, m_keys)
            if causal:
                stop = min(stop, i + 1)
            if stop <= start:
                continue
            s = (k[start:stop] @ q[i]) * scale
            m_new = max(m, float(s.max()))
            alpha = math.exp(m - m_new)
            p = np.exp(s - m_new)
            l = alpha * l + float(p.sum())
            acc = alpha * acc + p @ v[start:stop]
            m = m_new
        out[i] = acc / l
        lse[i] = m + math.log(l)
    return (out, lse)
