import numpy as np


def solve(logits: list[list[list[float]]], tokens: list[list[int]], ignore: int) -> float:
    """Align logits with the next token and exclude ignored targets from the denominator."""
    raise NotImplementedError
