import random
from collections import deque

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1500, "cpp": 80, "rust": 80}
MOD = 1_000_000_007


def reference(n, edges, src, dst):
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    ways = [0] * n
    ways[src] = 1
    queue = deque(i for i in range(n) if indeg[i] == 0)
    while queue:
        u = queue.popleft()
        w = ways[u]
        for v in adj[u]:
            if w:
                ways[v] = (ways[v] + w) % MOD
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return ways[dst]


def _random_dag(seed, n, m, name, span=None):
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    edges = []
    for _ in range(m):
        i = rng.randrange(n - 1)
        j = rng.randint(i + 1, n - 1 if span is None else min(n - 1, i + span))
        edges.append([order[i], order[j]])
    rng.shuffle(edges)
    return {"_name": name, "n": n, "edges": edges, "src": order[0], "dst": order[-1]}


def _diamonds(k):
    # 0 -> {1, 2} -> 3 -> {4, 5} -> 6 ... : 2^k routes
    edges = []
    for d in range(k):
        a = 3 * d
        edges += [[a, a + 1], [a, a + 2], [a + 1, a + 3], [a + 2, a + 3]]
    return {"_name": f"{k} diamonds: 2^{k} routes", "n": 3 * k + 1, "edges": edges, "src": 0, "dst": 3 * k}


def functional_cases():
    return [
        {"_name": "example", "n": 5, "edges": [[0, 1], [0, 2], [1, 3], [2, 3], [2, 3], [3, 4], [1, 4]], "src": 0, "dst": 4},
        {"_name": "src == dst", "n": 3, "edges": [[0, 1], [1, 2]], "src": 1, "dst": 1},
        {"_name": "one stage", "n": 1, "edges": [], "src": 0, "dst": 0},
        {"_name": "unreachable", "n": 4, "edges": [[0, 1], [2, 3]], "src": 0, "dst": 3},
        {"_name": "dst before src", "n": 3, "edges": [[0, 1], [1, 2]], "src": 2, "dst": 0},
        {"_name": "parallel edges", "n": 2, "edges": [[0, 1], [0, 1], [0, 1]], "src": 0, "dst": 1},
        {"_name": "feeder that src cannot reach", "n": 4, "edges": [[3, 1], [0, 1], [1, 2], [3, 2]], "src": 0, "dst": 2},
        _diamonds(10),
        _diamonds(80),
        _random_dag(1, 8, 14, "random n=8"),
        _random_dag(2, 40, 160, "random n=40"),
        _random_dag(3, 3000, 9000, "random n=3000, local edges", span=20),
    ]


def performance_case(seed: int = 0):
    return _random_dag(seed, 100_000, 300_000, "perf", span=50)


def build() -> Problem:
    return Problem(
        slug="dag_path_count",
        title="Counting routes through a pipeline DAG",
        difficulty="medium",
        summary="Dynamic programming in topological order: the number of distinct routes from source to sink, modulo a prime.",
        params=["n", "edges", "src", "dst"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "topological sort", "dynamic programming"],
    )
