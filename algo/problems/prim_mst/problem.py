import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 25, "rust": 25}


def reference(points):
    n = len(points)
    if n <= 1:
        return 0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    rest = list(range(1, n))
    best = [abs(xs[v] - xs[0]) + abs(ys[v] - ys[0]) for v in rest]
    total = 0
    while rest:
        j = min(range(len(rest)), key=best.__getitem__)
        total += best[j]
        u = rest[j]
        rest[j], best[j] = rest[-1], best[-1]
        rest.pop()
        best.pop()
        ux, uy = xs[u], ys[u]
        best = [min(b, abs(xs[v] - ux) + abs(ys[v] - uy)) for b, v in zip(best, rest)]
    return total


def _random_case(seed, n, span, name):
    rng = random.Random(seed)
    return {"_name": name, "points": [[rng.randint(0, span), rng.randint(0, span)] for _ in range(n)]}


def functional_cases():
    return [
        {"_name": "example", "points": [[0, 0], [2, 2], [3, 10], [5, 2], [7, 0]]},
        {"_name": "one rack", "points": [[4, 7]]},
        {"_name": "two racks, same spot", "points": [[3, 3], [3, 3]]},
        {"_name": "two racks", "points": [[0, 0], [1000000, 1000000]]},
        {"_name": "a line", "points": [[0, 5], [9, 5], [3, 5], [4, 5], [20, 5]]},
        {"_name": "a square, all ties", "points": [[0, 0], [0, 1], [1, 0], [1, 1]]},
        _random_case(1, 40, 50, "random n=40, many ties"),
        _random_case(2, 600, 10**6, "random n=600"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 1500, 10**6, "perf")


def build() -> Problem:
    return Problem(
        slug="prim_mst",
        title="Wire the racks (Prim's algorithm)",
        difficulty="medium",
        summary="Prim's algorithm on a complete graph: grow one tree from a start rack, always adding the cheapest rack to reach.",
        params=["points"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "minimum spanning tree", "prim", "greedy"],
    )
