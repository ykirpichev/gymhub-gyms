from typing import TypedDict


class SuffixReport(TypedDict):
    distinct: int
    counts: list[int]


def solve(text: str, queries: list[str]) -> SuffixReport:
    pass
