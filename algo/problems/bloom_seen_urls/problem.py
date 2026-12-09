import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2500, "cpp": 30, "rust": 30}

MASK = (1 << 64) - 1


def _mix(x):
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def reference(urls, m, k):
    # the set of 1-bits as a Python set
    ones, out = set(), []
    for i, x in enumerate(urls):
        a = _mix(x)
        b = _mix(a)
        pos = {((a + j * b) & MASK) % m for j in range(k)}
        if pos <= ones:
            out.append(i)
        else:
            ones |= pos
    return out


def _random(seed, n, universe, m, k, name):
    rng = random.Random(seed)
    return {"_name": name, "urls": [rng.randrange(universe) for _ in range(n)], "m": m, "k": k}


def functional_cases():
    return [
        {"_name": "example", "urls": [3, 8, 3, 21, 8, 5], "m": 16, "k": 2},
        {"_name": "all distinct, big filter", "urls": list(range(50)), "m": 4096, "k": 3},
        {"_name": "all repeats", "urls": [42] * 10, "m": 64, "k": 4},
        {"_name": "m = 1", "urls": [1, 2, 3, 4], "m": 1, "k": 3},
        {"_name": "k = 1", "urls": [5, 9, 5, 13, 9], "m": 8, "k": 1},
        {"_name": "a saturating filter", "urls": list(range(200)), "m": 64, "k": 2},
        {"_name": "large ids", "urls": [2**62 - 1, 2**61, 2**62 - 1, 0], "m": 1000, "k": 5},
        _random(1, 3000, 2000, 8192, 4, "random 3000"),
        _random(2, 20000, 30000, 100000, 7, "random 20000"),
    ]


def performance_case(seed: int = 0):
    rng = random.Random(seed)
    return {"_name": "perf", "urls": [rng.randrange(2**40) if rng.random() < 0.8 else rng.randrange(20000) for _ in range(200000)],
            "m": 2**21, "k": 7}


def build() -> Problem:
    return Problem(
        slug="bloom_seen_urls",
        title="Skip URLs the crawler has already fetched",
        difficulty="medium",
        summary="A Bloom filter: set membership in a fixed bit array with no false negatives and a tunable false-positive rate.",
        params=["urls", "m", "k"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["bloom filter", "hashing", "streaming", "probabilistic"],
    )
