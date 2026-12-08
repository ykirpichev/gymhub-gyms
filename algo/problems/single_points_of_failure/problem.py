import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 120, "rust": 120}


def reference(n, edges):
    adj = [[] for _ in range(n)]
    for eid, (u, v) in enumerate(edges):
        if u != v:
            adj[u].append((v, eid))
            adj[v].append((u, eid))
    index = [-1] * n
    low = [0] * n
    pos = [0] * n
    bridges, cuts, counter = [], set(), 0
    for root in range(n):
        if index[root] != -1:
            continue
        index[root] = low[root] = counter
        counter += 1
        root_children = 0
        frames = [(root, -1)]
        while frames:
            u, in_edge = frames[-1]
            if pos[u] < len(adj[u]):
                v, eid = adj[u][pos[u]]
                pos[u] += 1
                if eid == in_edge:
                    continue
                if index[v] == -1:
                    index[v] = low[v] = counter
                    counter += 1
                    frames.append((v, eid))
                    if u == root:
                        root_children += 1
                elif index[v] < low[u]:
                    low[u] = index[v]
            else:
                frames.pop()
                if frames:
                    p = frames[-1][0]
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > index[p]:
                        bridges.append([min(p, u), max(p, u)])
                    if p != root and low[u] >= index[p]:
                        cuts.add(p)
        if root_children >= 2:
            cuts.add(root)
    bridges.sort()
    return {"bridges": bridges, "cut_vertices": sorted(cuts)}


def _random_case(seed, n, m, name):
    rng = random.Random(seed)
    return {"_name": name, "n": n, "edges": [[rng.randrange(n), rng.randrange(n)] for _ in range(m)]}


def _cactus(seed, n, name):
    # Loops and tree edges mixed: a path, with random shortcuts and some doubled edges.
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    edges = [[order[i], order[i + 1]] for i in range(n - 1)]
    for _ in range(n // 6):
        i = rng.randrange(n - 1)
        j = min(n - 1, i + rng.randint(2, 6))
        edges.append([order[j], order[i]])
    for _ in range(n // 20):
        edges.append(list(rng.choice(edges)))
    rng.shuffle(edges)
    return {"_name": name, "n": n, "edges": edges}


def _perf(seed, n, m, name):
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    edges = [[order[i], order[i + 1]] for i in range(n - 1)]  # a Hamiltonian path: DFS can go n deep
    while len(edges) < m:
        i = rng.randrange(n - 1)
        edges.append([order[i], order[min(n - 1, i + rng.randint(2, 40))]])  # local shortcuts: many blocks, some bridges
    for i in range(0, n - 1, 97):
        if rng.random() < 0.5:
            edges.append([order[i], order[i + 1]])  # doubled cables
    rng.shuffle(edges)
    return {"_name": name, "n": n, "edges": edges}


def functional_cases():
    return [
        {"_name": "example", "n": 7, "edges": [[0, 1], [1, 2], [2, 0], [1, 3], [3, 4], [4, 5], [5, 3], [5, 6], [6, 5]]},
        {"_name": "one switch", "n": 1, "edges": []},
        {"_name": "one switch with a self-loop", "n": 1, "edges": [[0, 0]]},
        {"_name": "two switches, one cable", "n": 2, "edges": [[1, 0]]},
        {"_name": "two switches, two cables", "n": 2, "edges": [[0, 1], [1, 0]]},
        {"_name": "path", "n": 4, "edges": [[2, 3], [0, 1], [1, 2]]},
        {"_name": "cycle", "n": 5, "edges": [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]]},
        {"_name": "star", "n": 5, "edges": [[0, 1], [0, 2], [0, 3], [0, 4]]},
        {"_name": "root with two loops (bowtie)", "n": 5, "edges": [[0, 1], [1, 2], [2, 0], [0, 3], [3, 4], [4, 0]]},
        {"_name": "disconnected with isolated switch", "n": 6, "edges": [[0, 1], [2, 3], [3, 4], [4, 2], [4, 4]]},
        _random_case(1, 10, 9, "random n=10 m=9"),
        _random_case(2, 30, 34, "random n=30 m=34"),
        _cactus(3, 200, "loops and doubled cables n=200"),
        _cactus(4, 4000, "loops and doubled cables n=4000"),
    ]


def performance_case(seed: int = 0):
    return _perf(seed, 100_000, 150_000, "perf")


def build() -> Problem:
    return Problem(
        slug="single_points_of_failure",
        title="Single points of failure",
        difficulty="hard",
        summary="One DFS with low-link values finds the links (bridges) and the switches (articulation points) whose failure splits a cluster network.",
        params=["n", "edges"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "dfs", "bridges", "articulation points"],
    )
