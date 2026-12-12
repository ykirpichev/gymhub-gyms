import numpy as np
from numpy.typing import NDArray


def solve(x: list[list[float]], mask: list[list[bool]]) -> NDArray[np.float64]:
    masked = np.where(np.asarray(mask, dtype=bool), np.asarray(x, dtype=np.float64), -np.inf)
    m = masked.max(axis=1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return (m + np.log(np.exp(masked - m).sum(axis=1, keepdims=True))).squeeze(1)
