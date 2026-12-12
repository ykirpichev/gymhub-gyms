import numpy as np


def solve(
    q: list[list[float]],
    d: list[list[float]],
    tau: float,
    logq: list[float] | None,
) -> float:
    """Use other documents in a batch as negatives and correct for sampling bias."""
    raise NotImplementedError
