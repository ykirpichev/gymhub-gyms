import heapq
import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1200, "cpp": 12, "rust": 12}


def reference(stream, p):
    low, high = [], []  # low: max-heap (negated) of the r smallest; high: min-heap of the rest
    out = []
    for n, x in enumerate(stream, start=1):
        if low and x <= -low[0]:
            heapq.heappush(low, -x)
        else:
            heapq.heappush(high, x)
        r = (p * n + 99) // 100
        while len(low) > r:
            heapq.heappush(high, -heapq.heappop(low))
        while len(low) < r:
            heapq.heappush(low, -heapq.heappop(high))
        out.append(-low[0])
    return out


def _random_case(seed, n, high, p, name):
    rng = random.Random(seed)
    return {"_name": name, "stream": [rng.randint(1, high) for _ in range(n)], "p": p}


def functional_cases():
    return [
        {"_name": "example", "stream": [120, 80, 95, 300, 90, 85, 100, 110, 70, 400], "p": 90},
        {"_name": "empty stream", "stream": [], "p": 50},
        {"_name": "p = 50 is the lower median", "stream": [5, 1, 4, 2, 3, 6], "p": 50},
        {"_name": "p = 100 is the running max", "stream": [3, 9, 2, 11, 5], "p": 100},
        {"_name": "p = 1 is the running min", "stream": [3, 9, 2, 11, 1], "p": 1},
        {"_name": "duplicates", "stream": [7, 7, 7, 1, 7, 9, 9], "p": 75},
        {"_name": "increasing", "stream": list(range(1, 21)), "p": 95},
        {"_name": "decreasing", "stream": list(range(20, 0, -1)), "p": 99},
        {"_name": "negative values", "stream": [-5, 3, -1, 0, -8, 2], "p": 60},
        _random_case(1, 100, 50, 95, "random n=100 p=95"),
        _random_case(2, 5000, 100000, 99, "random n=5000 p=99"),
        _random_case(3, 3000, 1000, 37, "random n=3000 p=37"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 200_000, 1_000_000, 99, "perf")


def build() -> Problem:
    return Problem(
        slug="running_percentile",
        title="Running p99 latency",
        difficulty="hard",
        summary="Two heaps split at a moving rank: the nearest-rank percentile of a stream after every new value.",
        params=["stream", "p"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["heap", "streaming", "order statistics"],
    )
