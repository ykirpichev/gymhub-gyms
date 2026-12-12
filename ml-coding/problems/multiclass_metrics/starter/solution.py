from typing import TypedDict

import numpy as np
from numpy.typing import NDArray


class Metrics(TypedDict):
    confusion: NDArray[np.int64]
    precision: NDArray[np.float64]
    recall: NDArray[np.float64]
    f1: NDArray[np.float64]
    macro_precision: float
    macro_recall: float
    macro_f1: float
    micro_precision: float
    micro_recall: float
    micro_f1: float


def solve(y_true: list[int], y_pred: list[int], num_classes: int) -> Metrics:
    """Return a dict: confusion (K x K), per-class precision/recall/f1, macro_* and micro_* averages."""
    raise NotImplementedError
