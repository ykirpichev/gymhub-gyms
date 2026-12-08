import random
from collections import deque

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1200, "cpp": 40, "rust": 40}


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
            break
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
    in_s = [lv >= 0 for lv in level]
    cut = [i for i, (u, v, c) in enumerate(links) if in_s[u] and not in_s[v]]
    return {"cost": flow, "links": cut}


def _random_case(seed, n, m, max_c, name):
    rng = random.Random(seed)
    links = [[rng.randrange(n), rng.randrange(n), rng.randint(1, max_c)] for _ in range(m)]
    return {"_name": name, "n": n, "links": links, "src": 0, "dst": n - 1}


def _layered(seed, n, m, max_c, name, width=50):
    rng = random.Random(seed)
    layers = (n - 2) // width
    node = lambda layer, i: 1 + layer * width + i  # noqa: E731
    links = [[0, node(0, i), rng.randint(1, max_c)] for i in range(width)]
    links += [[node(layers - 1, i), n - 1, rng.randint(1, max_c)] for i in range(width)]
    while len(links) < m:
        layer = rng.randrange(layers - 1)
        a, b = (layer, layer + 1) if rng.random() < 0.9 else (layer + 1, layer)
        links.append([node(a, rng.randrange(width)), node(b, rng.randrange(width)), rng.randint(1, max_c)])
    rng.shuffle(links)
    return {"_name": name, "n": n, "links": links, "src": 0, "dst": n - 1}


def functional_cases():
    return [
        {"_name": "example", "n": 4, "links": [[0, 1, 4], [0, 2, 2], [1, 3, 2], [2, 3, 5], [1, 2, 1]], "src": 0, "dst": 3},
        {"_name": "one link", "n": 2, "links": [[0, 1, 3]], "src": 0, "dst": 1},
        {"_name": "already unreachable", "n": 3, "links": [[1, 0, 3], [2, 1, 1]], "src": 0, "dst": 2},
        {"_name": "tie: cut nearest src", "n": 3, "links": [[0, 1, 5], [1, 2, 5]], "src": 0, "dst": 2},
        {"_name": "parallel links", "n": 3, "links": [[0, 1, 1], [0, 1, 2], [1, 2, 9]], "src": 0, "dst": 2},
        {"_name": "link back into S is kept", "n": 3, "links": [[0, 1, 1], [2, 0, 7], [1, 2, 4]], "src": 0, "dst": 2},
        {"_name": "src is not node 0", "n": 5, "links": [[4, 2, 3], [2, 1, 2], [4, 3, 2], [3, 1, 4], [2, 3, 1], [1, 0, 9]], "src": 4, "dst": 1},
        _random_case(1, 6, 12, 5, "random n=6"),
        _random_case(2, 12, 40, 9, "random n=12"),
        _random_case(3, 60, 300, 20, "random n=60"),
        _layered(4, 1002, 10_000, 100, "layered n=1002", width=20),
    ]


def performance_case(seed: int = 0):
    return _layered(seed, 5002, 60_000, 10**6, "perf")


def build() -> Problem:
    return Problem(
        slug="min_cut",
        title="Quarantine a compromised segment (min cut)",
        difficulty="hard",
        summary="Max flow, then one search in the residual graph: the cheapest set of links to cut, and the cut closest to the source.",
        params=["n", "links", "src", "dst"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "min cut", "max flow"],
    )
