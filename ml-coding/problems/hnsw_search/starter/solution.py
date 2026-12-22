from collections.abc import Callable


Graph = dict[int, list[int]]


def solve(
    dist: Callable[[int], float],
    layers: list[Graph],
    entry: int,
    deleted: set[int],
    ef: int,
    k: int,
) -> list[int]:
    """Return up to k ids that are not deleted, closest first."""
    raise NotImplementedError
