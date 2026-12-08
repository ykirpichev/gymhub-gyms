import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1000, "cpp": 25, "rust": 25}


def reference(free):
    n = len(free)
    best = None  # (size, k, start), compared as (-size, k, start)
    stack = []  # indices with strictly increasing free memory
    left = [0] * n
    for i in range(n):
        while stack and free[stack[-1]] >= free[i]:
            stack.pop()
        left[i] = stack[-1] + 1 if stack else 0
        stack.append(i)
    stack = []
    for i in range(n - 1, -1, -1):
        while stack and free[stack[-1]] >= free[i]:
            stack.pop()
        right = stack[-1] - 1 if stack else n - 1
        stack.append(i)
        k = right - left[i] + 1
        cand = (-(free[i] * k), k, left[i])
        if best is None or cand < best:
            best = cand
    size, k, start = -best[0], best[1], best[2]
    if size == 0:
        return [0, 0, 1]
    return [size, start, k]


def _random_case(seed, n, high, name):
    rng = random.Random(seed)
    return {"_name": name, "free": [rng.randint(0, high) for _ in range(n)]}


def functional_cases():
    return [
        {"_name": "example", "free": [30, 70, 80, 75, 20, 90]},
        {"_name": "one GPU", "free": [24]},
        {"_name": "all full", "free": [0, 0, 0]},
        {"_name": "equal GPUs: use them all", "free": [16, 16, 16, 16]},
        {"_name": "tie: fewer GPUs win", "free": [40, 80, 10]},
        {"_name": "tie: same size, leftmost", "free": [50, 0, 50]},
        {"_name": "a full GPU splits the row", "free": [10, 10, 0, 9, 9, 9]},
        {"_name": "increasing", "free": [1, 2, 3, 4, 5, 6]},
        {"_name": "valley", "free": [9, 8, 1, 8, 9]},
        _random_case(1, 30, 12, "random n=30"),
        _random_case(2, 3000, 1000, "random n=3000"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 300_000, 80, "perf")


def build() -> Problem:
    return Problem(
        slug="tensor_parallel_group",
        title="Place a tensor-parallel group",
        difficulty="hard",
        summary="A monotonic stack finds, for every GPU, the widest run it limits: the biggest model a contiguous GPU group can hold.",
        params=["free"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["monotonic stack", "arrays"],
    )
