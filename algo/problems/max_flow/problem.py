import random
from collections import deque

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1000, "cpp": 40, "rust": 40}


def reference(n, links, src, dst):
    to, cap, adj = [], [], [[] for _ in range(n)]
    for u, v, c in links:
        adj[u].append(len(to)); to.append(v); cap.append(c)
        adj[v].append(len(to)); to.append(u); cap.append(0)
    flow = 0
    while True:
        level = [-1] * n
        level[src] = 0
        queue = deque([src])
        while queue:
            u = queue.popleft()
            for e in adj[u]:
                if cap[e] > 0 and level[to[e]] < 0:
                    level[to[e]] = level[u] + 1
                    queue.append(to[e])
        if level[dst] < 0:
            return flow
        it = [0] * n
        path, u = [], src
        while True:
            if u == dst:
                f = min(cap[e] for e in path)
                for e in path:
                    cap[e] -= f
                    cap[e ^ 1] += f
                flow += f
                path, u = [], src
                continue
            edges = adj[u]
            while it[u] < len(edges):
                e = edges[it[u]]
                if cap[e] > 0 and level[to[e]] == level[u] + 1:
                    break
                it[u] += 1
            if it[u] < len(edges):
                path.append(edges[it[u]])
                u = to[edges[it[u]]]
            else:
                if not path:
                    break
                level[u] = -1
                e = path.pop()
                u = to[e ^ 1]
                it[u] += 1


def _random_case(seed, n, m, max_c, name):
    rng = random.Random(seed)
    links = [[rng.randrange(n), rng.randrange(n), rng.randint(0, max_c)] for _ in range(m)]
    return {"_name": name, "n": n, "links": links, "src": 0, "dst": n - 1}


def _layered(seed, n, m, max_c, name, width=20):
    rng = random.Random(seed)
    layers = (n - 2) // width
    node = lambda layer, i: 1 + layer * width + i  # noqa: E731
    links = [[0, node(0, i), rng.randint(1, max_c)] for i in range(width)]
    links += [[node(layers - 1, i), n - 1, rng.randint(1, max_c)] for i in range(width)]
    while len(links) < m:
        layer = rng.randrange(layers - 1)
        if rng.random() < 0.1:
            links.append([node(layer + 1, rng.randrange(width)), node(layer, rng.randrange(width)), rng.randint(1, max_c)])
        else:
            links.append([node(layer, rng.randrange(width)), node(layer + 1, rng.randrange(width)), rng.randint(1, max_c)])
    rng.shuffle(links)
    return {"_name": name, "n": n, "links": links, "src": 0, "dst": n - 1}


def functional_cases():
    return [
        {"_name": "example", "n": 4, "links": [[0, 1, 3], [0, 2, 2], [1, 2, 5], [1, 3, 2], [2, 3, 3]], "src": 0, "dst": 3},
        {"_name": "one link", "n": 2, "links": [[0, 1, 7]], "src": 0, "dst": 1},
        {"_name": "wrong direction", "n": 2, "links": [[1, 0, 7]], "src": 0, "dst": 1},
        {"_name": "no links", "n": 3, "links": [], "src": 2, "dst": 0},
        {"_name": "parallel links add up", "n": 2, "links": [[0, 1, 2], [0, 1, 3], [1, 0, 4]], "src": 0, "dst": 1},
        {"_name": "greedy trap needs a reverse edge", "n": 4, "links": [[0, 1, 1], [0, 2, 1], [1, 2, 1], [1, 3, 1], [2, 3, 1]], "src": 0, "dst": 3},
        {"_name": "zero capacities and self-loop", "n": 3, "links": [[0, 1, 0], [1, 2, 5], [0, 0, 9], [0, 2, 1]], "src": 0, "dst": 2},
        {"_name": "large capacities", "n": 4, "links": [[0, 1, 10**12], [1, 3, 10**12], [0, 2, 10**12], [2, 1, 1], [2, 3, 5]], "src": 0, "dst": 3},
        {"_name": "src is not site 0", "n": 5, "links": [[3, 1, 4], [1, 0, 2], [3, 4, 1], [4, 0, 6], [1, 4, 3]], "src": 3, "dst": 0},
        _random_case(1, 6, 14, 9, "random n=6"),
        _random_case(2, 30, 150, 20, "random n=30"),
        _layered(3, 402, 4000, 50, "layered n=402"),
    ]


def performance_case(seed: int = 0):
    return _layered(seed, 5002, 60_000, 10**6, "perf", width=50)


def build() -> Problem:
    return Problem(
        slug="max_flow",
        title="Checkpoint replication bandwidth (max flow)",
        difficulty="hard",
        summary="Dinic's algorithm: BFS levels and blocking flows over a residual graph give the most bandwidth between two clusters.",
        params=["n", "links", "src", "dst"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "max flow", "Dinic"],
    )
