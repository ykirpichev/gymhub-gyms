import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 800, "cpp": 35, "rust": 35}


def reference(sizes, budget):
    a = sorted(sizes)
    lo, hi, pairs = 0, len(a) - 1, 0
    while lo < hi:
        if a[lo] + a[hi] <= budget:
            pairs += hi - lo
            lo += 1
        else:
            hi -= 1
    return pairs


def _case(seed, n, high, budget, name):
    rng = random.Random(seed)
    return {"_name": name, "sizes": [rng.randint(1, high) for _ in range(n)], "budget": budget}


def functional_cases():
    return [
        {"_name": "example", "sizes": [30, 10, 50, 20, 45], "budget": 60},
        {"_name": "one model", "sizes": [5], "budget": 100},
        {"_name": "nothing fits", "sizes": [40, 50, 60], "budget": 80},
        {"_name": "everything fits", "sizes": [1, 2, 3, 4], "budget": 100},
        {"_name": "exactly the budget", "sizes": [40, 40, 40], "budget": 80},
        {"_name": "equal sizes just over", "sizes": [41, 41, 41], "budget": 81},
        _case(1, 30, 50, 50, "random n=30"),
        _case(2, 2000, 10**6, 10**6, "random n=2000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 200_000, 10**9, 10**9, "perf")


def build() -> Problem:
    return Problem(
        slug="pair_budget",
        title="Pairs of models that fit one GPU",
        difficulty="easy",
        summary="Sort, then walk two pointers inward: count the pairs of models whose combined memory fits a budget in O(n log n).",
        params=["sizes", "budget"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["two pointers", "sorting"],
    )
