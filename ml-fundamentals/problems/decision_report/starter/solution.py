import numpy as np


def solve(
    val_scores: list[float],
    val_labels: list[int],
    test_scores: list[float],
    test_labels: list[int],
    cost_fp: float,
    cost_fn: float,
    resamples: list[list[int]],
) -> dict[str, float | str | bool | list[float]]:
    raise NotImplementedError
