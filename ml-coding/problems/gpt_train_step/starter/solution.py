from typing import TypedDict

import numpy as np
from numpy.typing import NDArray


Floats = NDArray[np.float64]


class Block(TypedDict):
    ln1_g: list[float]
    ln1_b: list[float]
    wq: list[list[float]]
    wk: list[list[float]]
    wv: list[list[float]]
    wo: list[list[float]]
    ln2_g: list[float]
    ln2_b: list[float]
    w1: list[list[float]]
    b1: list[float]
    w2: list[list[float]]
    b2: list[float]


class Weights(TypedDict):
    wte: list[list[float]]
    wpe: list[list[float]]
    lnf_g: list[float]
    lnf_b: list[float]
    blocks: list[Block]


def solve(tokens: list[list[int]], w: Weights, n_heads: int) -> tuple[float, dict]:
    """Return (loss, grads), with grads nested like w."""
    raise NotImplementedError
