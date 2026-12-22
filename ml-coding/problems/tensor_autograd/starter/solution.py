from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


class Tensor:
    data: NDArray[np.float64]
    grad: NDArray[np.float64]

    def __init__(self, data: ArrayLike) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)

    def __add__(self, other: Tensor | float) -> Tensor:
        raise NotImplementedError

    # Add the other operators and methods from the table.

    def backward(self) -> None:
        raise NotImplementedError
