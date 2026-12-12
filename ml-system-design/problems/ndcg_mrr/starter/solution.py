from typing import TypedDict


class RankingMetrics(TypedDict):
    ndcg: float
    mrr: float


def solve(rankings: list[list[int]], k: int) -> RankingMetrics:
    pass
