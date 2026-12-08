import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 6000, "cpp": 40, "rust": 40}


def reference(n, edges, queries):
    INF = float("inf")
    out = []
    by_source = {}
    for s, _ in queries:
        if s in by_source:
            continue
        dist = [INF] * n
        dist[s] = 0
        for _ in range(n - 1):
            changed = False
            for u, v, w in edges:
                if dist[u] != INF and dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
                    changed = True
            if not changed:
                break
        by_source[s] = dist
    # negative cycle anywhere: Bellman-Ford from a virtual source
    h = [0] * n
    for _ in range(n):
        for u, v, w in edges:
            if h[u] + w < h[v]:
                h[v] = h[u] + w
    if any(h[u] + w < h[v] for u, v, w in edges):
        return []
    for s, t in queries:
        d = by_source[s][t]
        out.append(None if d == INF else d)
    return out


def _no_negative_cycles(seed, n, m, name, extra=None):
    # w = base + p[u] - p[v]: some edges are negative, but every cycle has weight sum(base) >= 0
    rng = random.Random(seed)
    p = [rng.randint(0, 5000) for _ in range(n)]
    edges = []
    for _ in range(m):
        u, v = rng.randrange(n), rng.randrange(n)
        edges.append([u, v, rng.randint(0, 3000) + p[u] - p[v]])
    case = {"_name": name, "n": n, "edges": edges}
    case.update(extra or {})
    return case


def _queries(seed, n, count, sources):
    rng = random.Random(seed + 99)
    starts = [rng.randrange(n) for _ in range(sources)]
    return [[rng.choice(starts), rng.randrange(n)] for _ in range(count)]


def functional_cases():
    return [
        {"_name": "example", "n": 3, "edges": [[0, 1, 4], [1, 2, -3], [0, 2, 2]], "queries": [[0, 2], [2, 0], [1, 2]]},
        {"_name": "one service", "n": 1, "edges": [], "queries": [[0, 0]]},
        {"_name": "no route", "n": 4, "edges": [[0, 1, -1], [2, 3, 5]], "queries": [[0, 3], [3, 2], [1, 1]]},
        {"_name": "negative cycle elsewhere", "n": 5, "edges": [[0, 1, 2], [3, 4, -2], [4, 3, 1]], "queries": [[0, 1]]},
        {"_name": "zero-weight cycle", "n": 3, "edges": [[0, 1, -2], [1, 2, 1], [2, 0, 1]], "queries": [[0, 2], [2, 1]]},
        _no_negative_cycles(1, 25, 70, "random n=25", {"queries": _queries(1, 25, 40, 6)}),
        _no_negative_cycles(2, 200, 900, "random n=200", {"queries": _queries(2, 200, 400, 40)}),
    ]


def performance_case(seed: int = 0):
    return _no_negative_cycles(seed, 600, 3000, "perf", {"queries": _queries(seed, 600, 2000, 150)})


def build() -> Problem:
    return Problem(
        slug="johnson_paths",
        title="Many route queries on a sparse mesh",
        difficulty="hard",
        summary="Johnson's algorithm: Bellman-Ford once to find potentials, then Dijkstra from each source on non-negative weights.",
        params=["n", "edges", "queries"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "shortest path", "johnson", "dijkstra", "bellman-ford"],
    )
