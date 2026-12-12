import random
from typing import TypedDict


class Split(TypedDict):
    train: list[int]
    validation: list[int]
    test: list[int]


def solve(n: int, fractions: list[float], labels: list[int | str] | None, seed: int) -> Split:
    """Return train, validation and test index lists. Raise ValueError when the sizes cannot add up."""
    raise NotImplementedError
