import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 4000, "cpp": 5, "rust": 5}


def reference(freq):
    n = len(freq)
    prefix = [0]
    for f in freq:
        prefix.append(prefix[-1] + f)
    cost = [[0] * (n + 1) for _ in range(n + 1)]
    for length in range(1, n + 1):
        for i in range(n - length + 1):
            j = i + length
            row_i = cost[i]
            best = min(row_i[r] + cost[r + 1][j] for r in range(i, j))
            row_i[j] = best + prefix[j] - prefix[i]
    return cost[0][n]


def _random_case(seed, n, name):
    rng = random.Random(seed)
    return {"_name": name, "freq": [rng.randint(1, 1000) for _ in range(n)]}


def functional_cases():
    return [
        {"_name": "example", "freq": [34, 8, 50]},
        {"_name": "no keys", "freq": []},
        {"_name": "one key", "freq": [5]},
        {"_name": "greedy root loses", "freq": [10, 9, 9]},
        {"_name": "all equal, 7 keys", "freq": [1] * 7},
        {"_name": "skewed", "freq": [1, 2, 4, 8, 16, 32, 64]},
        _random_case(1, 12, "random n=12"),
        _random_case(2, 120, "random n=120"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 200, "perf")


def build() -> Problem:
    return Problem(
        slug="optimal_bst",
        title="A lookup tree shaped by traffic",
        difficulty="hard",
        summary="Optimal binary search tree: interval DP over which key becomes the root, O(n^3), with Knuth's speed-up as a follow-up.",
        params=["freq"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["dynamic programming", "interval dp", "binary search tree"],
    )
