import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1500, "cpp": 16, "rust": 16}


def reference(days, reservations):
    diff = [0] * (days + 1)
    for start, end, gpus in reservations:
        diff[start] += gpus
        diff[end] -= gpus
    usage, running = [], 0
    for d in range(days):
        running += diff[d]
        usage.append(running)
    return usage


def _case(seed, days, r, max_len, name):
    rng = random.Random(seed)
    out = []
    for _ in range(r):
        start = rng.randrange(days)
        end = min(days, start + rng.randint(1, max_len))
        out.append([start, end, rng.randint(1, 64)])
    return {"_name": name, "days": days, "reservations": out}


def functional_cases():
    return [
        {"_name": "example", "days": 6, "reservations": [[0, 3, 8], [2, 5, 4], [4, 6, 2]]},
        {"_name": "no reservations", "days": 4, "reservations": []},
        {"_name": "the whole plan", "days": 5, "reservations": [[0, 5, 3]]},
        {"_name": "ends on the last day", "days": 3, "reservations": [[2, 3, 1], [1, 3, 2]]},
        {"_name": "identical ranges", "days": 4, "reservations": [[1, 3, 2]] * 5},
        {"_name": "one day", "days": 1, "reservations": [[0, 1, 7], [0, 1, 1]]},
        _case(1, 20, 15, 8, "random days=20"),
        _case(2, 2000, 3000, 500, "random days=2000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 500_000, 200_000, 200_000, "perf")


def build() -> Problem:
    return Problem(
        slug="gpu_reservations",
        title="Daily GPU usage from reservations",
        difficulty="medium",
        summary="A difference array: apply many range reservations in O(1) each, then one prefix-sum pass gives the usage of every day.",
        params=["days", "reservations"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["prefix sums", "difference array"],
    )
