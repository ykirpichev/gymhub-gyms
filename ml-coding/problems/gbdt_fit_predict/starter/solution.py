import numpy as np


def solve(
    X: list[list[float]],
    y: list[int],
    X_test: list[list[float]],
    rounds: int,
    depth: int,
    lr: float,
    lam: float,
    min_child: float,
    bins: int,
) -> tuple[list[float], list[float]]:
    """Return (training loss before and after every round, test probabilities)."""
    raise NotImplementedError
