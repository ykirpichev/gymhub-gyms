import random
from collections import deque

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 90, "rust": 90}


def reference(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    nxt = [-1] * n
    prv = [-1] * n
    for u in range(n):
        for v in adj[u]:
            if prv[v] == -1:
                nxt[u], prv[v] = v, u
                break
    INF = float("inf")
    while True:
        dist = [INF] * n
        queue = deque(u for u in range(n) if nxt[u] == -1)
        for u in queue:
            dist[u] = 0
        found = False
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                w = prv[v]
                if w == -1:
                    found = True
                elif dist[w] == INF:
                    dist[w] = dist[u] + 1
                    queue.append(w)
        if not found:
            break
        it = [0] * n
        for start in range(n):
            if nxt[start] != -1:
                continue
            stack = [start]
            while stack:
                u = stack[-1]
                if it[u] == len(adj[u]):
                    dist[u] = INF
                    stack.pop()
                    continue
                v = adj[u][it[u]]
                it[u] += 1
                w = prv[v]
                if w == -1:
                    for x in stack:
                        y = adj[x][it[x] - 1]
                        nxt[x], prv[y] = y, x
                    break
                if dist[w] == dist[u] + 1:
                    stack.append(w)
    return n - sum(1 for v in nxt if v != -1)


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
    return {"_name": name, "n": n, "edges": edges}


def functional_cases():
    return [
        {"_name": "example", "n": 6, "edges": [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [2, 5]]},
        {"_name": "one task", "n": 1, "edges": []},
        {"_name": "no edges", "n": 4, "edges": []},
        {"_name": "one chain", "n": 5, "edges": [[3, 4], [0, 1], [2, 3], [1, 2]]},
        {"_name": "star: one source, four consumers", "n": 5, "edges": [[0, 1], [0, 2], [0, 3], [0, 4]]},
        {"_name": "diamond", "n": 4, "edges": [[0, 1], [0, 2], [1, 3], [2, 3]]},
        {"_name": "no skipping over a task", "n": 3, "edges": [[0, 1], [1, 2], [0, 2], [0, 2]]},
        {"_name": "greedy trap", "n": 4, "edges": [[0, 3], [0, 1], [2, 3]]},
        _random_dag(1, 8, 10, "random n=8"),
        _random_dag(2, 40, 80, "random n=40"),
        _random_dag(3, 3000, 9000, "random n=3000", span=30),
    ]


def performance_case(seed: int = 0):
    return _random_dag(seed, 30_000, 120_000, "perf", span=60)


def build() -> Problem:
    return Problem(
        slug="min_worker_chains",
        title="Fewest warm workers for a task DAG (path cover)",
        difficulty="hard",
        summary="Minimum path cover of a DAG: split every task into an out-copy and an in-copy, and the answer is n minus a maximum matching.",
        params=["n", "edges"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "path cover", "bipartite matching"],
    )
