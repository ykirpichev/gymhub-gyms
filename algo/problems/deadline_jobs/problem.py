import heapq
import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1500, "cpp": 100, "rust": 100}


def reference(jobs):
    heap = []
    for deadline, value in sorted(jobs):
        heapq.heappush(heap, value)
        if len(heap) > deadline:
            heapq.heappop(heap)
    return sum(heap)


def _case(seed, n, max_deadline, name):
    rng = random.Random(seed)
    return {"_name": name, "jobs": [[rng.randint(1, max_deadline), rng.randint(1, 1000)] for _ in range(n)]}


def functional_cases():
    return [
        {"_name": "example", "jobs": [[2, 50], [1, 10], [2, 20], [1, 40], [3, 30]]},
        {"_name": "no jobs", "jobs": []},
        {"_name": "same deadline", "jobs": [[2, 5], [2, 9], [2, 7], [2, 1]]},
        {"_name": "plenty of time", "jobs": [[100, 3], [50, 4], [70, 5]]},
        {"_name": "ties", "jobs": [[1, 5], [1, 5], [2, 5], [2, 5]]},
        {"_name": "a late big job", "jobs": [[1, 1], [1, 2], [3, 100], [2, 3], [2, 4]]},
        _case(1, 12, 5, "random n=12"),
        _case(2, 3000, 800, "random n=3000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 200_000, 100_000, "perf")


def build() -> Problem:
    return Problem(
        slug="deadline_jobs",
        title="Most valuable eval jobs before their deadlines",
        difficulty="medium",
        summary="Unit jobs with deadlines and values: sort by deadline and keep the best set in a min-heap, dropping the cheapest when time runs out.",
        params=["jobs"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["greedy", "heap"],
    )
