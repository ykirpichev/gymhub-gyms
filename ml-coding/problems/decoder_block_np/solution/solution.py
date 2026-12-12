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


FloatArray = NDArray[np.float64]


def solve(x: list[list[float]], w: Weights, n_heads: int) -> NDArray[np.float64]:
    inputs = np.asarray(x, dtype=float)
    weights = {key: np.asarray(val, dtype=float) for key, val in w.items()}
    t, dm = inputs.shape
    d = dm // n_heads

    def rms(z: FloatArray, g: FloatArray) -> FloatArray:
        return z / np.sqrt((z * z).mean(axis=-1, keepdims=True) + 1e-6) * g

    def split(z: FloatArray) -> FloatArray:
        return z.reshape(t, n_heads, d).transpose(1, 0, 2)

    n = rms(inputs, weights["g1"])
    q, k, v = split(n @ weights["wq"]), split(n @ weights["wk"]), split(n @ weights["wv"])
    s = q @ k.transpose(0, 2, 1) / np.sqrt(d)
    s = np.where(np.triu(np.ones((t, t), dtype=bool), 1), -np.inf, s)
    s = s - s.max(axis=-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=-1, keepdims=True)
    att = (p @ v).transpose(1, 0, 2).reshape(t, dm) @ weights["wo"]
    h = inputs + att
    n2 = rms(h, weights["g2"])
    gate = n2 @ weights["w_gate"]
    mlp = (gate * np.exp(-np.logaddexp(0.0, -gate)) * (n2 @ weights["w_up"])) @ weights["w_down"]
    return h + mlp
