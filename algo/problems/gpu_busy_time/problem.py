import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 800}


def reference(kernels):
    if not kernels:
        return [0, 0]
    spans = sorted(kernels)
    busy = gap = 0
    cur_start, cur_end = spans[0]
    for start, end in spans[1:]:
        if start <= cur_end:  # overlaps or touches the running span
            cur_end = max(cur_end, end)
        else:
            busy += cur_end - cur_start
            gap = max(gap, start - cur_end)
            cur_start, cur_end = start, end
    busy += cur_end - cur_start
    return [busy, gap]


def _random_case(seed, n, span, max_len, name):
    rng = random.Random(seed)
    kernels = []
    for _ in range(n):
        start = rng.randint(0, span)
        kernels.append([start, start + rng.randint(1, max_len)])
    return {"_name": name, "kernels": kernels}


def functional_cases():
    return [
        {"_name": "example", "kernels": [[40, 55], [0, 10], [5, 20], [20, 25], [30, 32]]},
        {"_name": "no kernels", "kernels": []},
        {"_name": "one kernel", "kernels": [[7, 9]]},
        {"_name": "touching kernels leave no gap", "kernels": [[0, 3], [3, 6], [6, 10]]},
        {"_name": "nested kernels", "kernels": [[0, 100], [10, 20], [50, 60]]},
        {"_name": "identical kernels", "kernels": [[4, 8], [4, 8], [4, 8]]},
        {"_name": "two streams interleaved", "kernels": [[0, 4], [2, 6], [10, 12], [11, 15], [30, 31]]},
        {"_name": "largest gap first", "kernels": [[0, 1], [100, 101], [102, 103]]},
        _random_case(1, 40, 300, 15, "random n=40"),
        _random_case(2, 2000, 200000, 60, "random n=2000"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 200_000, 50_000_000, 400, "perf")


def build() -> Problem:
    return Problem(
        slug="gpu_busy_time",
        title="GPU busy time from a kernel trace",
        difficulty="easy",
        summary="Sort kernel intervals and sweep them once: total busy time and the longest idle gap.",
        params=["kernels"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["sorting", "intervals", "sweep line"],
    )
