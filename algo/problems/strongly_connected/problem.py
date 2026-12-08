import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1500, "cpp": 120, "rust": 120}


def reference(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    index = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    pos = [0] * n
    stack, comps, counter = [], [], 0
    for start in range(n):
        if index[start] != -1:
            continue
        index[start] = low[start] = counter
        counter += 1
        stack.append(start)
        on_stack[start] = True
        frames = [start]
        while frames:
            u = frames[-1]
            if pos[u] < len(adj[u]):
                v = adj[u][pos[u]]
                pos[u] += 1
                if index[v] == -1:
                    index[v] = low[v] = counter
                    counter += 1
                    stack.append(v)
                    on_stack[v] = True
                    frames.append(v)
                elif on_stack[v] and index[v] < low[u]:
                    low[u] = index[v]
            else:
                frames.pop()
                if frames and low[u] < low[frames[-1]]:
                    low[frames[-1]] = low[u]
                if low[u] == index[u]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == u:
                            break
                    comps.append(sorted(comp))
    comps.sort()
    return comps


def _random_case(seed, n, m, name):
    rng = random.Random(seed)
    return {"_name": name, "n": n, "edges": [[rng.randrange(n), rng.randrange(n)] for _ in range(m)]}


def _clusters(seed, n, size, extra, name):
    # Many small loops joined by one-way edges: lots of components of different sizes.
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    edges = []
    for start in range(0, n, size):
        group = order[start:start + rng.randint(1, size) if start + size < n else n]
        for i in range(len(group) - 1):
            edges.append([group[i], group[i + 1]])
        edges.append([group[-1], group[0]])
    for _ in range(extra):
        a, b = sorted(rng.sample(range(n), 2))
        edges.append([order[a], order[b]])  # forward in `order` only: rarely closes a new loop
    rng.shuffle(edges)
    return {"_name": name, "n": n, "edges": edges}


def _perf(seed, n, m, name):
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    edges = [[order[i], order[(i + 1) % n]] for i in range(n)]  # one cycle through everyone: DFS depth n
    while len(edges) < m:
        edges.append([rng.randrange(n), rng.randrange(n)])
    rng.shuffle(edges)
    return {"_name": name, "n": n, "edges": edges}


def functional_cases():
    return [
        {"_name": "example", "n": 6, "edges": [[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [4, 3], [5, 4]]},
        {"_name": "one service", "n": 1, "edges": []},
        {"_name": "no edges", "n": 4, "edges": []},
        {"_name": "self-loops and parallel edges", "n": 3, "edges": [[0, 0], [0, 1], [0, 1], [1, 1], [2, 2]]},
        {"_name": "two services calling each other", "n": 2, "edges": [[1, 0], [0, 1]]},
        {"_name": "a chain is all singletons", "n": 5, "edges": [[0, 1], [1, 2], [2, 3], [3, 4]]},
        {"_name": "an edge into a finished loop", "n": 5, "edges": [[3, 4], [4, 3], [0, 3], [0, 1], [1, 0], [2, 1]]},
        {"_name": "big loop", "n": 7, "edges": [[i, (i + 3) % 7] for i in range(7)]},
        _random_case(1, 12, 15, "random n=12 m=15"),
        _random_case(2, 40, 60, "random n=40 m=60"),
        _clusters(3, 300, 6, 200, "many small loops n=300"),
        _perf(4, 5000, 9000, "one long cycle n=5000"),
    ]


def performance_case(seed: int = 0):
    return _perf(seed, 100_000, 250_000, "perf")


def build() -> Problem:
    return Problem(
        slug="strongly_connected",
        title="Strongly connected services",
        difficulty="medium",
        summary="Tarjan's algorithm with an explicit stack: group the services of a call graph into strongly connected components.",
        params=["n", "edges"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "dfs", "strongly connected components"],
    )
