import random
from typing import Literal


SamplingMode = Literal["uniform_with_replacement", "uniform_without_replacement", "weighted", "stratified"]


def solve(
    n: int,
    k: int,
    mode: SamplingMode,
    seed: int,
    weights: list[float] | None,
    labels: list[int | str] | None,
) -> list[int]:
    """Draw k indices. mode is uniform with or without replacement, weighted, or stratified."""
    raise NotImplementedError
