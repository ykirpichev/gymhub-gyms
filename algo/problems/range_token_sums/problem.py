import random
from itertools import accumulate

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 800, "cpp": 9, "rust": 9}


def reference(tokens, queries):
    prefix = list(accumulate(tokens, initial=0))
    return [prefix[r + 1] - prefix[l] for l, r in queries]


def _case(seed, n, q, name):
    rng = random.Random(seed)
    tokens = [rng.randint(0, 10**6) for _ in range(n)]
    queries = []
    for _ in range(q):
        a, b = rng.randrange(n), rng.randrange(n)
        queries.append([min(a, b), max(a, b)])
    return {"_name": name, "tokens": tokens, "queries": queries}


def functional_cases():
    return [
        {"_name": "example", "tokens": [5, 3, 8, 6, 2, 7], "queries": [[1, 3], [0, 5], [4, 4]]},
        {"_name": "one step", "tokens": [9], "queries": [[0, 0], [0, 0]]},
        {"_name": "zeros", "tokens": [0, 0, 4, 0], "queries": [[0, 1], [0, 3], [2, 2], [3, 3]]},
        {"_name": "first and last", "tokens": [1, 2, 3, 4, 5], "queries": [[0, 0], [4, 4], [0, 4], [1, 4], [0, 3]]},
        _case(1, 30, 20, "random n=30"),
        _case(2, 3000, 3000, "random n=3000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 200_000, 200_000, "perf")


def build() -> Problem:
    return Problem(
        slug="range_token_sums",
        title="Tokens processed between two steps",
        difficulty="easy",
        summary="Prefix sums: answer many range-sum questions over training steps in O(1) each after one O(n) pass.",
        params=["tokens", "queries"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["prefix sums"],
    )
