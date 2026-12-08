import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1200, "cpp": 10, "rust": 10}


def reference(tokens, target):
    best, total, l = 0, 0, 0
    for r, t in enumerate(tokens):
        total += t
        while total >= target:
            if best == 0 or r - l + 1 < best:
                best = r - l + 1
            total -= tokens[l]
            l += 1
    return best


def _case(seed, n, high, target, name):
    rng = random.Random(seed)
    return {"_name": name, "tokens": [rng.randint(1, high) for _ in range(n)], "target": target}


def functional_cases():
    return [
        {"_name": "example", "tokens": [3, 1, 4, 1, 5, 9, 2, 6], "target": 15},
        {"_name": "empty", "tokens": [], "target": 5},
        {"_name": "one batch is enough", "tokens": [2, 3, 20, 1], "target": 20},
        {"_name": "the whole list", "tokens": [1, 1, 1, 1], "target": 4},
        {"_name": "never reached", "tokens": [1, 2, 3], "target": 7},
        {"_name": "target 1", "tokens": [5, 5], "target": 1},
        _case(1, 25, 10, 30, "random n=25"),
        _case(2, 3000, 1000, 40_000, "random n=3000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 500_000, 1000, 2_000_000, "perf")


def build() -> Problem:
    return Problem(
        slug="shortest_token_run",
        title="Shortest run of batches that reaches a token target",
        difficulty="medium",
        summary="A window that grows on the right and shrinks on the left: the fewest consecutive batches whose tokens reach a target, in O(n).",
        params=["tokens", "target"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["sliding window", "two pointers"],
    )
