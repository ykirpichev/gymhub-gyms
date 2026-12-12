from typing import TypedDict


class FailurePoints(TypedDict):
    bridges: list[list[int]]
    cut_vertices: list[int]


def solve(n: int, edges: list[list[int]]) -> FailurePoints:
    pass
