import numpy as np


Gradient = list["float | Gradient"]


def solve(grads: list[Gradient], max_norm: float) -> list[float | list[Gradient]]:
    arrays = [np.asarray(g, dtype=float) for g in grads]
    norm = float(np.sqrt(sum(float((a * a).sum()) for a in arrays)))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-6)
        arrays = [a * scale for a in arrays]
    return [norm, [a.tolist() for a in arrays]]
