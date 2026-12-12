from typing import TypedDict

import numpy as np
from numpy.typing import NDArray


class Weights(TypedDict):
    g1: list[float]
    g2: list[float]
    wq: list[list[float]]
    wk: list[list[float]]
    wv: list[list[float]]
    wo: list[list[float]]
    w_gate: list[list[float]]
    w_up: list[list[float]]
    w_down: list[list[float]]


def solve(x: list[list[float]], w: Weights, n_heads: int) -> NDArray[np.float64]:
    x = np.asarray(x, dtype=float)
    w = {key: np.asarray(val, dtype=float) for key, val in w.items()}
    t, dm = x.shape
    d = dm // n_heads

    def rms(z, g):
        return z / np.sqrt((z * z).mean(axis=-1, keepdims=True) + 1e-6) * g

    def split(z):
        return z.reshape(t, n_heads, d).transpose(1, 0, 2)

    n = rms(x, w["g1"])
    q, k, v = split(n @ w["wq"]), split(n @ w["wk"]), split(n @ w["wv"])
    s = q @ k.transpose(0, 2, 1) / np.sqrt(d)
    s = np.where(np.triu(np.ones((t, t), dtype=bool), 1), -np.inf, s)
    s = s - s.max(axis=-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=-1, keepdims=True)
    att = (p @ v).transpose(1, 0, 2).reshape(t, dm) @ w["wo"]
    h = x + att
    n2 = rms(h, w["g2"])
    gate = n2 @ w["w_gate"]
    mlp = (gate / (1 + np.exp(-gate)) * (n2 @ w["w_up"])) @ w["w_down"]
    return h + mlp
