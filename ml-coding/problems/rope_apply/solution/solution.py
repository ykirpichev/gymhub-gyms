import numpy as np


def solve(x, positions, base):
    x = np.asarray(x, dtype=float)
    d = x.shape[1]
    theta = base ** (-2.0 * np.arange(d // 2) / d)
    ang = np.asarray(positions, dtype=float)[:, None] * theta[None, :]
    c, s = np.cos(ang), np.sin(ang)
    even, odd = x[:, 0::2], x[:, 1::2]
    out = np.empty_like(x)
    out[:, 0::2] = even * c - odd * s
    out[:, 1::2] = even * s + odd * c
    return out
