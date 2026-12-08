import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 6000, "cpp": 25, "rust": 25}


def reference(n, edges):
    INF = float("inf")
    dist = [[INF] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0
    for u, v, w in edges:
        dist[u][v] = min(dist[u][v], w)
    for k in range(n):
        for i in range(n):
            if dist[i][k] == INF:
                continue
            for j in range(n):
                if dist[i][k] + dist[k][j] < dist[i][j]:
                    dist[i][j] = dist[i][k] + dist[k][j]
        if any(dist[i][i] < 0 for i in range(n)):
            return []
    return [[None if d == INF else d for d in row] for row in dist]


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


def functional_cases():
    return [
        {"_name": "example", "n": 3, "edges": [[0, 1, 5], [1, 2, -2], [0, 2, 4], [2, 0, 1]]},
        {"_name": "one service", "n": 1, "edges": [[0, 0, 7]]},
        {"_name": "no hops", "n": 3, "edges": []},
        {"_name": "parallel hops", "n": 2, "edges": [[0, 1, 8], [0, 1, 3], [1, 0, -1]]},
        {"_name": "negative self-hop", "n": 3, "edges": [[0, 1, 1], [2, 2, -1]]},
        {"_name": "negative cycle", "n": 4, "edges": [[0, 1, 2], [1, 2, -3], [2, 0, 0], [2, 3, 1]]},
        _no_negative_cycles(1, 12, 30, "random n=12"),
        _no_negative_cycles(2, 80, 600, "random n=80"),
    ]


def performance_case(seed: int = 0):
    return _no_negative_cycles(seed, 200, 4000, "perf")


def build() -> Problem:
    return Problem(
        slug="all_pairs_latency",
        title="A latency table for the whole mesh",
        difficulty="medium",
        summary="Floyd-Warshall: all-pairs shortest paths in O(n^3) by allowing one more intermediate node per round.",
        params=["n", "edges"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "shortest path", "floyd-warshall", "dynamic programming"],
    )
