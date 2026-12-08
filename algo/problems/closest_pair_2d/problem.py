import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 6000, "cpp": 80, "rust": 80}


def reference(points):
    pts = sorted(map(tuple, points))
    best = float("inf")
    # sweep with a window sorted by x; fine for a checker
    import bisect
    active = []                          # (y, x) of points within sqrt(best) in x
    left = 0
    for x, y in pts:
        while active and left < len(pts) and (x - pts[left][0]) ** 2 >= best:
            ax, ay = pts[left]
            del active[bisect.bisect_left(active, (ay, ax))]
            left += 1
        if best == float("inf"):
            lo, hi = 0, len(active)
        else:
            r = int(best ** 0.5) + 1
            lo, hi = bisect.bisect_left(active, (y - r, -10**18)), bisect.bisect_right(active, (y + r, 10**18))
        for ay, ax in active[lo:hi]:
            d = (ax - x) ** 2 + (ay - y) ** 2
            if d < best:
                best = d
        bisect.insort(active, (y, x))
    return best


def _random_case(seed, n, span, name):
    rng = random.Random(seed)
    return {"_name": name, "points": [[rng.randint(-span, span), rng.randint(-span, span)] for _ in range(n)]}


def functional_cases():
    return [
        {"_name": "example", "points": [[0, 0], [7, 1], [3, 5], [9, 9], [4, 6], [10, 2]]},
        {"_name": "two points", "points": [[-100000000, -100000000], [100000000, 100000000]]},
        {"_name": "duplicates", "points": [[5, 5], [1, 2], [5, 5], [9, 0]]},
        {"_name": "vertical line", "points": [[3, y * y] for y in range(2000)]},
        {"_name": "horizontal line", "points": [[x * 7, -4] for x in range(2000)]},
        {"_name": "grid", "points": [[x * 10, y * 10] for x in range(30) for y in range(30)] + [[155, 153]]},
        {"_name": "crosses the split", "points": [[0, 0], [1, 100], [2, 200], [3, 300], [100, 50], [101, 51], [200, 0], [201, 100]]},
        _random_case(1, 50, 100, "random n=50"),
        _random_case(2, 20000, 10**8, "random n=20000"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 100000, 10**8, "perf")


def build() -> Problem:
    return Problem(
        slug="closest_pair_2d",
        title="The two closest base stations",
        difficulty="hard",
        summary="Closest pair of points by divide and conquer: split by x, recurse, and check only a thin strip sorted by y.",
        params=["points"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["divide and conquer", "geometry", "closest pair", "merge"],
    )
