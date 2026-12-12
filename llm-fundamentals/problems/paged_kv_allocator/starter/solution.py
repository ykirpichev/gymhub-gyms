from typing import TypedDict


class Allocation(TypedDict):
    free: int
    lengths: dict[str, int]
    rejected: list[int]
    tables: dict[str, list[int]]


def solve(block_size: int, num_blocks: int, ops: list[list[int | str]]) -> Allocation:
    """Run the operations and return {"tables", "lengths", "free", "rejected"}."""
    pass
