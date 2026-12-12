import numpy as np


def solve(logits: list[list[list[float]]], tokens: list[list[int]], ignore: int) -> float:
    z = np.asarray(logits, dtype=float)[:, :-1]
    y = np.asarray(tokens)[:, 1:]
    keep = y != ignore
    if not keep.any():
        return 0.0
    z = z - z.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    safe = np.where(keep, y, 0)
    picked = np.take_along_axis(logp, safe[..., None], axis=-1)[..., 0]
    return float(-(picked * keep).sum() / keep.sum())
