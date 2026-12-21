import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 4000, "cpp": 6, "rust": 6}


def reference(dist):
    n = len(dist)
    if n == 1:
        return 0
    m = n - 1
    INF = float("inf")
    best = [[INF] * m for _ in range(1 << m)]
    for j in range(m):
        best[1 << j][j] = dist[0][j + 1]
    for mask in range(1, 1 << m):
        row = best[mask]
        for j in range(m):
            here = row[j]
            if here == INF:
                continue
            dj = dist[j + 1]
            for k in range(m):
                if not mask >> k & 1:
                    nxt = best[mask | 1 << k]
                    cost = here + dj[k + 1]
                    if cost < nxt[k]:
                        nxt[k] = cost
    full = best[(1 << m) - 1]
    return min(full[j] + dist[j + 1][0] for j in range(m))


def _random_case(seed, n, name):
    rng = random.Random(seed)
    dist = [[0 if i == j else rng.randint(1, 100000) for j in range(n)] for i in range(n)]
    return {"_name": name, "dist": dist}


def functional_cases():
    return [
        {"_name": "example", "dist": [[0, 2, 9, 10], [1, 0, 6, 4], [15, 7, 0, 8], [6, 3, 12, 0]]},
        {"_name": "one centre", "dist": [[0]]},
        {"_name": "two centres", "dist": [[0, 5], [7, 0]]},
        {"_name": "nearest neighbour loses", "dist": [[0, 1, 2, 3], [1, 0, 9, 9], [2, 9, 0, 1], [3, 9, 1, 0]]},
        {"_name": "zero distances", "dist": [[0] * 5 for _ in range(5)]},
        _random_case(1, 6, "random n=6"),
        _random_case(2, 11, "random n=11"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 13, "perf")


def build() -> Problem:
    return Problem(
        slug="tsp_tour",
        title="Minimum-cost tour with subset dynamic programming",
        difficulty="hard",
        summary="Travelling salesman with Held-Karp: dynamic programming over subsets, O(2^n · n^2) instead of n!.",
        params=["dist"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["dynamic programming", "bitmask", "tsp", "np-hard"],
    )
