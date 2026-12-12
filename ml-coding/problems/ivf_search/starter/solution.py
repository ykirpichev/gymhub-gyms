import numpy as np


def solve(
    centroids: list[list[float]],
    cells: list[list[int]],
    vectors: list[list[float]],
    query: list[float],
    nprobe: int,
    k: int,
) -> list[int]:
    """Find the nearest vectors in a limited set of cells and resolve distance ties."""
    raise NotImplementedError
