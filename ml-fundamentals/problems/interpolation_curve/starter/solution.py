import numpy as np


def solve(
    X: list[list[float]],
    y: list[float],
    X_test: list[list[float]],
    y_test: list[float],
    V: list[list[float]],
    widths: list[int],
    ridge: float,
) -> list[list[float] | int]:
    """Return [train_errors, test_errors, worst_width]."""
    raise NotImplementedError
