from typing import Literal


def solve(grid: int, block: int, n: int, mode: Literal["single", "stride"]) -> list[int]:
    total = grid * block
    if mode == "stride":
        return [j % total for j in range(n)]
    return [j if j < total else -1 for j in range(n)]
