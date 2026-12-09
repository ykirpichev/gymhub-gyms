import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1000, "cpp": 20, "rust": 20}

MASK = (1 << 64) - 1


def _mix(x):
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def reference(items, k, seed):
    n = len(items)
    slots = list(items[:k])
    for i in range(k, n):
        j = _mix(seed + i) % (i + 1)
        if j < k:
            slots[j] = items[i]
    return slots


def _random(seed, n, k, name):
    rng = random.Random(seed)
    return {"_name": name, "items": [rng.randrange(10**9) for _ in range(n)], "k": k, "seed": rng.randrange(10**9)}


def functional_cases():
    return [
        {"_name": "example", "items": [11, 12, 13, 14, 15, 16], "k": 3, "seed": 5},
        {"_name": "shorter than k", "items": [4, 5], "k": 5, "seed": 1},
        {"_name": "k equals the length", "items": [1, 2, 3], "k": 3, "seed": 9},
        {"_name": "k = 1", "items": list(range(100)), "k": 1, "seed": 2},
        {"_name": "repeated ids", "items": [7] * 50 + [8] * 50, "k": 4, "seed": 3},
        {"_name": "seed 0", "items": list(range(1000)), "k": 10, "seed": 0},
        _random(1, 5000, 50, "random 5000"),
        _random(2, 20000, 1, "random 20000, k = 1"),
    ]


def performance_case(seed: int = 0):
    return _random(seed, 300000, 1000, "perf")


def build() -> Problem:
    return Problem(
        slug="reservoir_shard_sample",
        title="A fixed-size sample of an endless log",
        difficulty="easy",
        summary="Reservoir sampling (Algorithm R): keep a uniform sample of k items from a stream of unknown length in O(k) memory.",
        params=["items", "k", "seed"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["reservoir sampling", "streaming", "randomized"],
    )
