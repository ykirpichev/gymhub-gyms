from typing import TypedDict


class Cut(TypedDict):
    cost: int
    links: list[int]


def solve(n: int, links: list[list[int]], src: int, dst: int) -> Cut:
    pass
