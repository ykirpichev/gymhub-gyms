import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 8, "rust": 8}


def reference(values):
    n = len(values)
    best = [0] * (n + 1)
    if n:
        best[1] = values[0]
    for i in range(2, n + 1):
        best[i] = max(best[i - 1], best[i - 2] + values[i - 1])
    chosen = []
    i = n
    while i >= 1:
        if i >= 2 and best[i] == best[i - 1]:
            i -= 1
        elif i == 1 and best[1] == 0:
            i -= 1
        else:
            chosen.append(i - 1)
            i -= 2
    return chosen[::-1]


def compare(got, want, case):
    values = case["values"]
    if not isinstance(got, (list, tuple)) or not all(isinstance(i, int) and not isinstance(i, bool) for i in got):
        raise AssertionError(f"expected a list of indices, got {got!r}")
    got = list(got)
    if got != sorted(set(got)):
        raise AssertionError(f"indices must be increasing and distinct, got {got[:20]!r}")
    if got and (got[0] < 0 or got[-1] >= len(values)):
        raise AssertionError(f"index out of range in {got[:20]!r}")
    for a, b in zip(got, got[1:]):
        if b == a + 1:
            raise AssertionError(f"stations {a} and {b} are neighbours")
    total, best = sum(values[i] for i in got), sum(values[i] for i in want)
    if total != best:
        raise AssertionError(f"your stations sum to {total}; the best is {best}")


def _random_case(seed, n, top, name):
    rng = random.Random(seed)
    return {"_name": name, "values": [rng.randint(0, top) for _ in range(n)]}


def functional_cases():
    return [
        {"_name": "example", "values": [4, 1, 3, 9, 2, 5]},
        {"_name": "no stages", "values": []},
        {"_name": "one stage", "values": [7]},
        {"_name": "two stages", "values": [3, 8]},
        {"_name": "largest first loses", "values": [5, 6, 5]},
        {"_name": "every other loses", "values": [9, 1, 1, 9]},
        {"_name": "all zero", "values": [0, 0, 0, 0]},
        {"_name": "all equal", "values": [2] * 9},
        _random_case(1, 40, 20, "random n=40"),
        _random_case(2, 5000, 10**6, "random n=5000"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 300000, 10**6, "perf")


def build() -> Problem:
    return Problem(
        slug="path_independent_set",
        title="Checkpoint stations on a ring road",
        difficulty="medium",
        summary="Maximum-weight independent set on a path: a two-line recurrence, then walk the table back to recover the choice.",
        params=["values"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["dynamic programming", "reconstruction", "greedy fails"],
        compare=compare,
    )
