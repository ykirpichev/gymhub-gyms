import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1500, "cpp": 40, "rust": 40}


def reference(deltas, k):
    seen, prefix, runs = {0: 1}, 0, 0
    for d in deltas:
        prefix += d
        runs += seen.get(prefix - k, 0)
        seen[prefix] = seen.get(prefix, 0) + 1
    return runs


def _case(seed, n, spread, k, name):
    rng = random.Random(seed)
    return {"_name": name, "deltas": [rng.randint(-spread, spread) for _ in range(n)], "k": k}


def functional_cases():
    return [
        {"_name": "example", "deltas": [3, -1, -2, 4, -4, 1], "k": 0},
        {"_name": "empty", "deltas": [], "k": 0},
        {"_name": "all zeros, k = 0", "deltas": [0, 0, 0, 0], "k": 0},
        {"_name": "negative k", "deltas": [2, -3, 1, -1, -2], "k": -3},
        {"_name": "no match", "deltas": [1, 1, 1], "k": 5},
        {"_name": "single element runs", "deltas": [7, 7, 7], "k": 7},
        _case(1, 40, 3, 2, "random n=40"),
        _case(2, 3000, 10, -4, "random n=3000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 300_000, 20, 7, "perf")


def build() -> Problem:
    return Problem(
        slug="runs_with_net_change",
        title="Runs of steps with a given net loss change",
        difficulty="medium",
        summary="Prefix sums plus a hash map of earlier prefixes: count the contiguous runs whose changes add up to exactly k, negatives included.",
        params=["deltas", "k"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["prefix sums", "hash map"],
    )
