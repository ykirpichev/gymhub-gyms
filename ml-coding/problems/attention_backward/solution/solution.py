import numpy as np
from numpy.typing import ArrayLike, NDArray


Floats = NDArray[np.float64]


def solve(
    x: ArrayLike,
    wq: ArrayLike,
    wk: ArrayLike,
    wv: ArrayLike,
    wo: ArrayLike,
    n_heads: int,
    grad_out: ArrayLike,
) -> tuple[Floats, dict[str, Floats]]:
    x, wq, wk, wv, wo, grad_out = (np.asarray(a, dtype=float) for a in (x, wq, wk, wv, wo, grad_out))
    T, D = x.shape
    d = D // n_heads

    def split(m: Floats) -> Floats:  # T x D -> H x T x d
        return m.reshape(T, n_heads, d).transpose(1, 0, 2)

    def merge(m: Floats) -> Floats:  # H x T x d -> T x D
        return m.transpose(1, 0, 2).reshape(T, D)

    q, k, v = split(x @ wq), split(x @ wk), split(x @ wv)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(d)
    scores = np.where(np.tri(T, dtype=bool), scores, -np.inf)
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    heads = merge(p @ v)
    out = heads @ wo

    d_heads = split(grad_out @ wo.T)
    dv = p.transpose(0, 2, 1) @ d_heads
    dp = d_heads @ v.transpose(0, 2, 1)
    ds = p * (dp - (dp * p).sum(axis=-1, keepdims=True)) / np.sqrt(d)
    dq = merge(ds @ k)
    dk = merge(ds.transpose(0, 2, 1) @ q)
    dv = merge(dv)
    grads = {
        "x": dq @ wq.T + dk @ wk.T + dv @ wv.T,
        "wq": x.T @ dq,
        "wk": x.T @ dk,
        "wv": x.T @ dv,
        "wo": heads.T @ grad_out,
    }
    return out, grads
