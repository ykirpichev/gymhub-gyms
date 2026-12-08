import random
from collections import deque

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 900, "cpp": 14, "rust": 14}


def reference(times, latencies, window):
    out = []
    dq = deque()  # indices; their latencies strictly decrease from front to back
    for i, (t, lat) in enumerate(zip(times, latencies)):
        while dq and latencies[dq[-1]] <= lat:
            dq.pop()
        dq.append(i)
        while times[dq[0]] <= t - window:
            dq.popleft()
        out.append(latencies[dq[0]])
    return out


def _random_case(seed, n, max_step, max_latency, window, name):
    rng = random.Random(seed)
    times, latencies, t = [], [], 0
    for _ in range(n):
        t += rng.randint(0, max_step)
        times.append(t)
        latencies.append(rng.randint(1, max_latency))
    return {"_name": name, "times": times, "latencies": latencies, "window": window}


def functional_cases():
    return [
        {"_name": "example", "times": [0, 1, 4, 5, 9, 10], "latencies": [12, 30, 8, 9, 7, 15], "window": 5},
        {"_name": "no samples", "times": [], "latencies": [], "window": 3},
        {"_name": "one sample", "times": [100], "latencies": [42], "window": 1},
        {"_name": "window 1 keeps only the same instant", "times": [0, 0, 1, 1, 2], "latencies": [5, 3, 1, 9, 2], "window": 1},
        {"_name": "same time, later sample not yet seen", "times": [3, 3, 3], "latencies": [1, 7, 2], "window": 10},
        {"_name": "huge window is a running max", "times": [0, 2, 4, 6, 8], "latencies": [4, 2, 6, 1, 5], "window": 1000},
        {"_name": "big gaps empty the window", "times": [0, 100, 200, 300], "latencies": [50, 10, 40, 20], "window": 50},
        {"_name": "decreasing latencies", "times": [0, 1, 2, 3, 4, 5], "latencies": [60, 50, 40, 30, 20, 10], "window": 3},
        _random_case(1, 60, 3, 100, 7, "random n=60"),
        _random_case(2, 4000, 5, 10000, 120, "random n=4000"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 300_000, 3, 1_000_000, 50_000, "perf")


def build() -> Problem:
    return Problem(
        slug="rolling_peak_latency",
        title="Rolling peak latency",
        difficulty="medium",
        summary="A monotonic deque over a time-based window: the worst latency of the last W seconds after every request.",
        params=["times", "latencies", "window"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["deque", "monotonic queue", "sliding window"],
    )
