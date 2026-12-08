import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 6000, "cpp": 16, "rust": 16}


def reference(n, links):
    cap = [[0] * n for _ in range(n)]
    for u, v, w in links:
        if u != v:
            cap[u][v] += w
            cap[v][u] += w
    alive = list(range(n))
    best = float("inf")
    while len(alive) > 1:
        tight = {v: 0 for v in alive}
        prev = last = None
        while tight:
            v = max(tight, key=tight.get)
            weight = tight.pop(v)
            prev, last = last, v
            row = cap[v]
            for u in tight:
                tight[u] += row[u]
        best = min(best, weight)
        for u in alive:
            cap[prev][u] += cap[last][u]
            cap[u][prev] = cap[prev][u]
        cap[prev][prev] = 0
        alive.remove(last)
    return best


def _random_case(seed, n, m, name):
    rng = random.Random(seed)
    links = [[rng.randrange(n), rng.randrange(n), rng.randint(1, 1000)] for _ in range(m)]
    return {"_name": name, "n": n, "links": links}


def _two_halves(seed, half, bridge):
    rng = random.Random(seed)
    links = []
    for base in (0, half):
        for i in range(half):
            for j in range(i + 1, half):
                if rng.random() < 0.5:
                    links.append([base + i, base + j, rng.randint(50, 1000)])
            links.append([base + i, base + (i + 1) % half, 1000])
    links.append([rng.randrange(half), half + rng.randrange(half), bridge])
    return {"_name": "two dense halves", "n": 2 * half, "links": links}


def functional_cases():
    return [
        {"_name": "example", "n": 4, "links": [[0, 1, 3], [1, 2, 1], [2, 3, 4], [3, 0, 2], [0, 2, 1]]},
        {"_name": "two racks", "n": 2, "links": [[0, 1, 5], [1, 0, 2]]},
        {"_name": "disconnected", "n": 5, "links": [[0, 1, 9], [1, 2, 9], [3, 4, 9]]},
        {"_name": "no links", "n": 3, "links": []},
        {"_name": "self-loops", "n": 3, "links": [[0, 0, 100], [0, 1, 2], [1, 2, 3], [2, 2, 50]]},
        {"_name": "cycle", "n": 6, "links": [[i, (i + 1) % 6, 10 + i] for i in range(6)]},
        _two_halves(1, 12, 7),
        _random_case(2, 20, 60, "random n=20"),
        _random_case(3, 60, 700, "random n=60"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 150, 3000, "perf")


def build() -> Problem:
    return Problem(
        slug="global_min_cut",
        title="The weakest split of a cluster network",
        difficulty="hard",
        summary="Global minimum cut: Karger's random contractions explain it, Stoer-Wagner computes it exactly in O(n^3).",
        params=["n", "links"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "minimum cut", "karger", "stoer-wagner", "randomized"],
    )
