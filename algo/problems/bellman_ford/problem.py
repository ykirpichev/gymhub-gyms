import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 4000, "cpp": 5, "rust": 5}


def reference(n, edges, source):
    INF = float("inf")
    dist = [INF] * n
    dist[source] = 0
    for _ in range(n - 1):
        for u, v, w in edges:
            if dist[u] != INF and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
    for u, v, w in edges:
        if dist[u] != INF and dist[u] + w < dist[v]:
            return []
    return [None if d == INF else d for d in dist]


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
        {"_name": "example", "n": 4, "edges": [[0, 1, 4], [0, 2, 5], [1, 2, -3], [2, 3, 2], [3, 1, 6]], "source": 0},
        {"_name": "one region", "n": 1, "edges": [], "source": 0},
        {"_name": "unreachable", "n": 4, "edges": [[0, 1, 3], [2, 3, -1]], "source": 0},
        {"_name": "negative self-move", "n": 3, "edges": [[0, 1, 2], [1, 1, -1], [1, 2, 2]], "source": 0},
        {"_name": "negative cycle reachable", "n": 4, "edges": [[0, 1, 1], [1, 2, -2], [2, 1, 1], [2, 3, 5]], "source": 0},
        {"_name": "negative cycle out of reach", "n": 5, "edges": [[0, 1, 2], [1, 2, 2], [3, 4, -5], [4, 3, 1], [3, 0, 1]], "source": 0},
        {"_name": "parallel moves", "n": 3, "edges": [[0, 1, 9], [0, 1, -2], [1, 2, 4], [0, 2, 3]], "source": 0},
        {"_name": "a long chain", "n": 300, "edges": [[i + 1, i, 0] for i in range(298, -1, -1)] + [[i, i + 1, -1] for i in range(298, -1, -1)], "source": 0},
        _no_negative_cycles(1, 30, 80, "random n=30", {"source": 0}),
        _no_negative_cycles(2, 300, 1500, "random n=300", {"source": 7}),
    ]


def performance_case(seed: int = 0):
    return _no_negative_cycles(seed, 1000, 5000, "perf", {"source": 0})


def build() -> Problem:
    return Problem(
        slug="bellman_ford",
        title="Region hops with rebates",
        difficulty="medium",
        summary="Bellman-Ford: shortest paths with negative edges in O(nm), and a reachable negative cycle detected by one more round.",
        params=["n", "edges", "source"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "shortest path", "bellman-ford", "negative cycle"],
    )
