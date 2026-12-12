from typing import TypedDict

import numpy as np


class Split(TypedDict):
    train: list[list[float]]
    test: list[list[float]]


def solve(train: list[list[float]], test: list[list[float]]) -> Split:
    """Standardize columns with the training mean and population standard deviation."""
    raise NotImplementedError
