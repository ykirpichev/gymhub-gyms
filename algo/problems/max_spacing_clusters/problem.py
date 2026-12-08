import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 14, "rust": 14}


def reference(points, k):
    n = len(points)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    rest = list(range(1, n))
    best = [(xs[v] - xs[0]) ** 2 + (ys[v] - ys[0]) ** 2 for v in rest]
    tree = []
    while rest:
        j = min(range(len(rest)), key=best.__getitem__)
        tree.append(best[j])
        u = rest[j]
        rest[j], best[j] = rest[-1], best[-1]
        rest.pop()
        best.pop()
        ux, uy = xs[u], ys[u]
        best = [min(b, (xs[v] - ux) ** 2 + (ys[v] - uy) ** 2) for b, v in zip(best, rest)]
    tree.sort(reverse=True)
    return tree[k - 2]


def _random_case(seed, n, k, span, name):
    rng = random.Random(seed)
    return {"_name": name, "points": [[rng.randint(0, span), rng.randint(0, span)] for _ in range(n)], "k": k}


def _blobs(seed, groups, per, k, name):
    rng = random.Random(seed)
    points = []
    for _ in range(groups):
        cx, cy = rng.randint(0, 100000), rng.randint(0, 100000)
        points += [[min(100000, max(0, cx + rng.randint(-300, 300))), min(100000, max(0, cy + rng.randint(-300, 300)))] for _ in range(per)]
    rng.shuffle(points)
    return {"_name": name, "points": points, "k": k}


def functional_cases():
    return [
        {"_name": "example", "points": [[0, 0], [1, 0], [0, 2], [10, 10], [11, 10], [30, 0]], "k": 3},
        {"_name": "two prompts", "points": [[5, 5], [8, 9]], "k": 2},
        {"_name": "every prompt alone", "points": [[0, 0], [3, 0], [0, 7], [4, 4]], "k": 4},
        {"_name": "duplicates", "points": [[2, 2], [2, 2], [2, 2], [9, 9]], "k": 2},
        {"_name": "duplicates must split", "points": [[2, 2], [2, 2], [2, 2]], "k": 3},
        {"_name": "ties", "points": [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]], "k": 3},
        _blobs(1, 5, 20, 5, "five blobs, k=5"),
        _blobs(2, 5, 20, 3, "five blobs, k=3"),
        _random_case(3, 300, 7, 100000, "random n=300"),
        _random_case(4, 500, 40, 1000, "random n=500, many ties"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 1200, 25, 100000, "perf")


def build() -> Problem:
    return Problem(
        slug="max_spacing_clusters",
        title="Topic clusters as far apart as possible",
        difficulty="medium",
        summary="Single-linkage clustering: the best spacing for k clusters is the (k-1)-th largest minimum-spanning-tree edge.",
        params=["points", "k"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "minimum spanning tree", "clustering", "greedy"],
    )
