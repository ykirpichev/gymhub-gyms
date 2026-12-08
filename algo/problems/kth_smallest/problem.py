import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 4000, "cpp": 18, "rust": 18}


def reference(values, k):
    return sorted(values)[k - 1]


def _random_case(seed, n, lo, hi, name, k=None):
    rng = random.Random(seed)
    values = [rng.randint(lo, hi) for _ in range(n)]
    return {"_name": name, "values": values, "k": k or rng.randint(1, n)}


def functional_cases():
    return [
        {"_name": "example", "values": [42, 7, 19, 7, 88, 3, 55], "k": 4},
        {"_name": "one value", "values": [5], "k": 1},
        {"_name": "smallest", "values": [9, 4, 6, 1, 8], "k": 1},
        {"_name": "largest", "values": [9, 4, 6, 1, 8], "k": 5},
        {"_name": "all equal", "values": [3] * 50000, "k": 25000},
        {"_name": "sorted", "values": list(range(50000)), "k": 49500},
        {"_name": "reversed", "values": list(range(50000, 0, -1)), "k": 7},
        _random_case(1, 30, -5, 5, "negatives and duplicates"),
        _random_case(2, 50000, -10**9, 10**9, "random n=50000"),
    ]


def performance_case(seed: int = 0):
    n = 1_000_000
    return _random_case(seed, n, 1, 1000, "perf", k=-(-99 * n // 100))


def build() -> Problem:
    return Problem(
        slug="kth_smallest",
        title="The p99 latency without sorting",
        difficulty="medium",
        summary="Quickselect: partition around a random pivot and recurse into one side only, expected O(n).",
        params=["values", "k"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["selection", "quickselect", "randomized", "partition"],
    )
