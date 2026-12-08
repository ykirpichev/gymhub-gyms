import random
from bisect import bisect_left, bisect_right

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 800, "cpp": 140, "rust": 140}


def reference(timestamps, queries):
    return [max(0, bisect_right(timestamps, hi) - bisect_left(timestamps, lo)) for lo, hi in queries]


def _case(seed, n, q, span, name):
    rng = random.Random(seed)
    ts = sorted(rng.randint(0, span) for _ in range(n))
    queries = []
    for _ in range(q):
        a, b = rng.randint(-5, span + 5), rng.randint(-5, span + 5)
        queries.append([min(a, b), max(a, b)] if rng.random() < 0.95 else [max(a, b), min(a, b)])
    return {"_name": name, "timestamps": ts, "queries": queries}


def functional_cases():
    return [
        {"_name": "example", "timestamps": [3, 5, 5, 8, 12, 12, 12, 20], "queries": [[5, 12], [0, 2], [12, 12], [9, 30]]},
        {"_name": "empty log", "timestamps": [], "queries": [[0, 10], [-5, 5]]},
        {"_name": "one line", "timestamps": [7], "queries": [[7, 7], [0, 6], [8, 9], [0, 100]]},
        {"_name": "all the same", "timestamps": [4, 4, 4, 4], "queries": [[4, 4], [3, 4], [4, 5], [5, 9], [0, 3]]},
        {"_name": "lo above hi", "timestamps": [1, 2, 3], "queries": [[3, 1], [2, 2]]},
        {"_name": "between lines", "timestamps": [10, 20, 30], "queries": [[11, 19], [21, 29], [10, 30], [31, 40]]},
        _case(1, 40, 30, 20, "random, many repeats"),
        _case(2, 3000, 2000, 10**6, "random n=3000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 200_000, 200_000, 10**9, "perf")


def build() -> Problem:
    return Problem(
        slug="count_in_range",
        title="Count log lines in a time range",
        difficulty="easy",
        summary="Lower and upper bounds on a sorted array: how many timestamps fall in each query range, in O(log n) per query.",
        params=["timestamps", "queries"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["binary search"],
    )
