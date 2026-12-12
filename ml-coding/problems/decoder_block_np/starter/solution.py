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
    """Assemble a pre-normalized decoder with causal attention and a gated MLP."""
    raise NotImplementedError
