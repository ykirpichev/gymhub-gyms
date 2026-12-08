import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 6000, "cpp": 25, "rust": 25}


def reference(points, queries):
    # points sorted by x; scan outwards from the query's x until the x gap alone exceeds the best distance
    import bisect
    order = sorted(range(len(points)), key=lambda i: points[i][0])
    xs = [points[i][0] for i in order]
    out = []
    for qx, qy in queries:
        best = (float("inf"), -1)
        start = bisect.bisect_left(xs, qx)
        for step in (1, -1):
            j = start if step == 1 else start - 1
            while 0 <= j < len(order):
                dx = xs[j] - qx
                if dx * dx > best[0]:
                    break
                i = order[j]
                d = (dx * dx + (points[i][1] - qy) ** 2, i)
                if d < best:
                    best = d
                j += step
        out.append(best[1])
    return out


def _random_case(seed, n, q, span, name):
    rng = random.Random(seed)
    return {"_name": name,
            "points": [[rng.randint(0, span), rng.randint(0, span)] for _ in range(n)],
            "queries": [[rng.randint(0, span), rng.randint(0, span)] for _ in range(q)]}


def functional_cases():
    return [
        {"_name": "example", "points": [[2, 3], [5, 4], [9, 6], [4, 7], [8, 1], [7, 2]], "queries": [[9, 2], [3, 6], [6, 3]]},
        {"_name": "one node", "points": [[5, 5]], "queries": [[0, 0], [1000000, 1000000], [5, 5]]},
        {"_name": "queries on nodes", "points": [[1, 1], [2, 2], [3, 3]], "queries": [[3, 3], [1, 1], [2, 2]]},
        {"_name": "duplicates", "points": [[4, 4], [1, 1], [4, 4], [1, 1]], "queries": [[4, 5], [0, 0]]},
        {"_name": "far away", "points": [[10, 10], [20, 10], [15, 30]], "queries": [[1000000, 0], [0, 1000000]]},
        {"_name": "a line", "points": [[i * 3, 7] for i in range(200)], "queries": [[i * 5 + 1, i % 9] for i in range(100)]},
        _random_case(1, 40, 40, 20, "random small with ties"),
        _random_case(2, 3000, 3000, 10**6, "random n=3000"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 30000, 10000, 10**6, "perf")


def build() -> Problem:
    return Problem(
        slug="nearest_neighbors_2d",
        title="Route each request to the nearest edge node",
        difficulty="hard",
        summary="A 2-d tree: split by x, then y, alternately; answer nearest-neighbour queries by pruning whole half-planes.",
        params=["points", "queries"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["kd-tree", "geometry", "nearest neighbour", "branch and bound"],
    )
