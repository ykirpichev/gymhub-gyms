import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1200, "cpp": 100, "rust": 100}


def reference(allocs):
    events = []
    for start, end, size in allocs:
        events.append((end, 0, -size))  # at equal times, frees (0) sort before allocations (1)
        events.append((start, 1, size))
    events.sort()
    live = peak = 0
    peak_time = 0
    i = 0
    while i < len(events):
        t = events[i][0]
        while i < len(events) and events[i][0] == t:
            live += events[i][2]
            i += 1
        if live > peak:
            peak, peak_time = live, t
    return [peak, peak_time]


def _random_case(seed, n, span, max_len, max_size, name):
    rng = random.Random(seed)
    allocs = []
    for _ in range(n):
        start = rng.randint(0, span)
        allocs.append([start, start + rng.randint(1, max_len), rng.randint(1, max_size)])
    return {"_name": name, "allocs": allocs}


def functional_cases():
    return [
        {"_name": "example", "allocs": [[0, 10, 4], [2, 5, 3], [5, 8, 6], [9, 12, 2]]},
        {"_name": "no allocations", "allocs": []},
        {"_name": "one allocation", "allocs": [[3, 7, 5]]},
        {"_name": "free and allocate at the same time", "allocs": [[0, 4, 8], [4, 9, 8]]},
        {"_name": "one big buffer beats many small", "allocs": [[0, 2, 1], [0, 2, 1], [0, 2, 1], [5, 6, 10]]},
        {"_name": "peak reached twice: earliest time", "allocs": [[0, 3, 5], [10, 13, 5], [20, 21, 4]]},
        {"_name": "nested", "allocs": [[0, 100, 1], [10, 90, 2], [20, 80, 4], [30, 70, 8]]},
        {"_name": "unsorted with equal starts", "allocs": [[6, 9, 2], [1, 6, 3], [1, 3, 3], [6, 7, 1]]},
        _random_case(1, 50, 200, 40, 64, "random n=50"),
        _random_case(2, 3000, 100000, 500, 4096, "random n=3000"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 200_000, 10_000_000, 5_000, 1 << 20, "perf")


def build() -> Problem:
    return Problem(
        slug="peak_memory",
        title="Peak memory of a training step",
        difficulty="medium",
        summary="Sweep allocation and free events in time order to find the peak of live memory and when it first happens.",
        params=["allocs"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["sorting", "sweep line", "events"],
    )
