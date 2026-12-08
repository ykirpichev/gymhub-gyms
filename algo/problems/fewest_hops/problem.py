import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1200, "cpp": 5, "rust": 5}


def reference(reach):
    n = len(reach)
    hops, end, far = 0, 0, 0
    for i in range(n - 1):
        far = max(far, i + reach[i])
        if i == end:
            if far <= i:
                return -1
            hops += 1
            end = far
            if end >= n - 1:
                return hops
    return hops


def _case(seed, n, high, zeros, name):
    rng = random.Random(seed)
    return {"_name": name, "reach": [0 if rng.random() < zeros else rng.randint(1, high) for _ in range(n)]}


def functional_cases():
    return [
        {"_name": "example", "reach": [2, 3, 1, 1, 4, 0, 1]},
        {"_name": "one node", "reach": [0]},
        {"_name": "blocked by a zero", "reach": [3, 2, 1, 0, 4]},
        {"_name": "first node reaches all", "reach": [10, 0, 0, 0]},
        {"_name": "all ones", "reach": [1, 1, 1, 1, 1]},
        {"_name": "zero at the start", "reach": [0, 5]},
        {"_name": "zero at the end is fine", "reach": [1, 1, 0]},
        _case(1, 30, 4, 0.15, "random n=30"),
        _case(2, 3000, 20, 0.2, "random n=3000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 500_000, 3000, 0.3, "perf")


def build() -> Problem:
    return Problem(
        slug="fewest_hops",
        title="Fewest relay hops across a data-center row",
        difficulty="medium",
        summary="Greedy by reach: the fewest forwarding hops from the first node to the last, treating each hop's reachable range as one BFS layer, in O(n).",
        params=["reach"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["greedy"],
    )
