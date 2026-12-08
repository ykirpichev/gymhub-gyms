import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 60, "rust": 60}


def reference(jobs):
    order = sorted(jobs, key=lambda job: job[0] / job[1], reverse=True)
    total = clock = 0
    for weight, minutes in order:
        clock += minutes
        total += weight * clock
    return total


def _random_case(seed, n, name):
    rng = random.Random(seed)
    return {"_name": name, "jobs": [[rng.randint(1, 100), rng.randint(1, 100)] for _ in range(n)]}


def functional_cases():
    return [
        {"_name": "example", "jobs": [[3, 5], [1, 2], [4, 2]]},
        {"_name": "one job", "jobs": [[7, 9]]},
        {"_name": "weight minus length loses", "jobs": [[3, 5], [1, 2]]},
        {"_name": "heaviest first loses", "jobs": [[10, 100], [9, 1], [1, 1]]},
        {"_name": "equal ratios", "jobs": [[2, 4], [1, 2], [3, 6], [5, 10]]},
        _random_case(1, 30, "random n=30"),
        _random_case(2, 2000, "random n=2000"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 200000, "perf")


def build() -> Problem:
    return Problem(
        slug="weighted_completion",
        title="Order the fine-tuning queue",
        difficulty="medium",
        summary="One GPU, many jobs: minimise the weighted sum of completion times with the ratio rule and an exchange argument.",
        params=["jobs"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["greedy", "scheduling", "exchange argument", "sorting"],
    )
