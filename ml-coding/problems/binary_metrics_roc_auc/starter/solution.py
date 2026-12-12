from typing import TypedDict

import numpy as np


class Metrics(TypedDict):
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc: float | None


def solve(y_true: list[int], scores: list[float], threshold: float) -> Metrics:
    """Return {"precision", "recall", "f1", "accuracy", "auc"}; predict 1 when score >= threshold."""
    raise NotImplementedError
