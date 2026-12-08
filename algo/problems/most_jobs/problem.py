import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 800, "cpp": 50, "rust": 50}


def reference(jobs):
    count, free_at = 0, float("-inf")
    for start, end in sorted(jobs, key=lambda job: job[1]):
        if start >= free_at:
            count += 1
            free_at = end
    return count


def _case(seed, n, span, max_len, name):
    rng = random.Random(seed)
    jobs = []
    for _ in range(n):
        s = rng.randrange(span)
        jobs.append([s, s + rng.randint(1, max_len)])
    return {"_name": name, "jobs": jobs}


def functional_cases():
    return [
        {"_name": "example", "jobs": [[1, 4], [3, 5], [0, 6], [5, 7], [3, 9], [5, 9], [6, 10], [8, 11]]},
        {"_name": "no jobs", "jobs": []},
        {"_name": "earliest start would fail", "jobs": [[0, 10], [1, 2], [3, 4]]},
        {"_name": "shortest first would fail", "jobs": [[0, 5], [4, 7], [6, 11]]},
        {"_name": "touching end to start", "jobs": [[0, 2], [2, 4], [4, 6]]},
        {"_name": "identical jobs", "jobs": [[1, 3]] * 4},
        {"_name": "nested", "jobs": [[0, 100], [10, 20], [30, 40], [50, 60]]},
        _case(1, 20, 30, 6, "random n=20"),
        _case(2, 3000, 10_000, 50, "random n=3000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 200_000, 10**9, 10**5, "perf")


def build() -> Problem:
    return Problem(
        slug="most_jobs",
        title="Most jobs on one GPU",
        difficulty="easy",
        summary="Interval scheduling: sort by end time and take every job that starts after the last one ends; an exchange argument proves it optimal.",
        params=["jobs"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["greedy", "sorting"],
    )
