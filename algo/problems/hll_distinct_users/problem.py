import math
import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1500, "cpp": 20, "rust": 20}

MASK = (1 << 64) - 1


def _mix(x):
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def _estimate(registers, m):
    alpha = 0.7213 / (1 + 1.079 / m)
    raw = alpha * m * m / math.fsum(2.0 ** -r for r in registers)
    empty = registers.count(0)
    return m * math.log(m / empty) if raw <= 2.5 * m and empty else raw


def reference(items, p, checkpoints):
    # recompute every estimate from the registers (fine for the tests' sizes)
    m = 1 << p
    registers = [0] * m
    wanted = set(checkpoints)
    out = []
    for i, x in enumerate(items):
        h = _mix(x)
        idx = h >> (64 - p)
        rest = (h << p) & MASK
        zeros = 64 - p if rest == 0 else min(64 - rest.bit_length(), 64 - p)
        registers[idx] = max(registers[idx], zeros + 1)
        if i in wanted:
            out.append(_estimate(registers, m))
    return out


def _random(seed, n, distinct, p, nck, name):
    rng = random.Random(seed)
    ids = [rng.randrange(2**62) for _ in range(distinct)]
    items = [rng.choice(ids) for _ in range(n)]
    cks = sorted(rng.sample(range(n), min(nck, n)))
    return {"_name": name, "items": items, "p": p, "checkpoints": cks}


def functional_cases():
    return [
        {"_name": "example", "items": [1, 2, 3, 2, 1, 4, 5, 6, 7, 8], "p": 4, "checkpoints": [2, 4, 9]},
        {"_name": "all equal", "items": [5] * 100, "p": 6, "checkpoints": [0, 99]},
        {"_name": "all distinct, p = 4", "items": list(range(5000)), "p": 4, "checkpoints": [0, 9, 99, 999, 4999]},
        {"_name": "all distinct, p = 16", "items": list(range(20000)), "p": 16, "checkpoints": [19999]},
        {"_name": "id 0 and large ids", "items": [0, 2**62 - 1, 2**61, 0], "p": 5, "checkpoints": [3]},
        _random(1, 3000, 500, 8, 50, "random 3000 over 500"),
        _random(2, 50000, 40000, 12, 200, "random 50000 over 40000"),
    ]


def performance_case(seed: int = 0):
    rng = random.Random(seed)
    items = [rng.randrange(2**62) if rng.random() < 0.7 else rng.randrange(1000) for _ in range(300000)]
    return {"_name": "perf", "items": items, "p": 14, "checkpoints": list(range(99, 300000, 100))}


def build() -> Problem:
    return Problem(
        slug="hll_distinct_users",
        title="Distinct users per day in 16 KB",
        difficulty="medium",
        summary="HyperLogLog: estimate the number of distinct items in a stream from m small registers, about 1.04/sqrt(m) relative error.",
        params=["items", "p", "checkpoints"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["hyperloglog", "streaming", "cardinality", "sketch"],
    )
