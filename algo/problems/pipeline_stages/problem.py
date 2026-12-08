import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1200, "cpp": 6, "rust": 6}


def _stages_needed(costs, limit):
    count, load = 1, 0
    for c in costs:
        if load + c > limit:
            count += 1
            load = 0
        load += c
    return count


def reference(costs, stages):
    lo, hi = max(costs), sum(costs)
    while lo < hi:
        mid = (lo + hi) // 2
        if _stages_needed(costs, mid) <= stages:
            hi = mid
        else:
            lo = mid + 1
    # Front-load: each stage takes as many layers as fit, leaving one layer for every later stage.
    sizes, i, n = [], 0, len(costs)
    for s in range(stages):
        later = stages - s - 1
        load, j = 0, i
        while j < n - later and load + costs[j] <= lo:
            load += costs[j]
            j += 1
        sizes.append(j - i)
        i = j
    return [lo, sizes]


def _random_case(seed, n, high, stages, name):
    rng = random.Random(seed)
    return {"_name": name, "costs": [rng.randint(1, high) for _ in range(n)], "stages": stages}


def functional_cases():
    return [
        {"_name": "example", "costs": [4, 6, 6, 6, 6, 6, 6, 9], "stages": 4},
        {"_name": "one stage holds everything", "costs": [3, 1, 4, 1, 5], "stages": 1},
        {"_name": "a stage per layer", "costs": [3, 1, 4, 1, 5], "stages": 5},
        {"_name": "one heavy layer sets the bottleneck", "costs": [1, 1, 50, 1, 1], "stages": 3},
        {"_name": "equal layers", "costs": [2, 2, 2, 2, 2, 2], "stages": 4},
        {"_name": "front-loading leaves one layer for each later stage", "costs": [1, 1, 1, 1], "stages": 3},
        {"_name": "two layers, two stages", "costs": [7, 3], "stages": 2},
        _random_case(1, 40, 20, 6, "random n=40"),
        _random_case(2, 2000, 1000, 37, "random n=2000"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 100_000, 10_000, 64, "perf")


def build() -> Problem:
    return Problem(
        slug="pipeline_stages",
        title="Balance pipeline stages",
        difficulty="medium",
        summary="Binary search on the answer: split layers into contiguous pipeline stages with the smallest bottleneck, then front-load them.",
        params=["costs", "stages"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["binary search", "greedy", "pipeline parallelism"],
    )
