import random
from collections import deque

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1500, "cpp": 90, "rust": 90}


def reference(n, edges):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    parent = [-1] * n
    up_w = [0] * n
    order = [0]
    seen = [False] * n
    seen[0] = True
    queue = deque([0])
    while queue:
        u = queue.popleft()
        for v, w in adj[u]:
            if not seen[v]:
                seen[v] = True
                parent[v], up_w[v] = u, w
                order.append(v)
                queue.append(v)
    size = [1] * n
    down = [0] * n
    for v in reversed(order[1:]):
        p = parent[v]
        size[p] += size[v]
        down[p] += down[v] + up_w[v] * size[v]
    answer = [0] * n
    answer[0] = down[0]
    for v in order[1:]:
        answer[v] = answer[parent[v]] + up_w[v] * (n - 2 * size[v])
    return answer


def _tree(seed, n, max_w, spread, name):
    rng = random.Random(seed)
    labels = list(range(n))
    rng.shuffle(labels)
    edges = []
    for i in range(1, n):
        j = rng.randint(max(0, i - spread), i - 1)
        a, b = labels[i], labels[j]
        edges.append([a, b, rng.randint(0, max_w)] if rng.random() < 0.5 else [b, a, rng.randint(0, max_w)])
    rng.shuffle(edges)
    return {"_name": name, "n": n, "edges": edges}


def functional_cases():
    return [
        {"_name": "example", "n": 5, "edges": [[0, 1, 2], [1, 2, 1], [1, 3, 3], [3, 4, 1]]},
        {"_name": "one worker", "n": 1, "edges": []},
        {"_name": "two workers", "n": 2, "edges": [[1, 0, 7]]},
        {"_name": "path", "n": 5, "edges": [[0, 1, 1], [1, 2, 1], [2, 3, 1], [3, 4, 1]]},
        {"_name": "star", "n": 5, "edges": [[2, 0, 1], [2, 1, 2], [2, 3, 3], [2, 4, 4]]},
        {"_name": "zero latencies", "n": 4, "edges": [[0, 1, 0], [1, 2, 0], [1, 3, 5]]},
        _tree(1, 10, 9, 3, "random n=10"),
        _tree(2, 300, 100, 300, "bushy n=300"),
        _tree(3, 5000, 10**6, 2, "deep n=5000"),
    ]


def performance_case(seed: int = 0):
    return _tree(seed, 100_000, 10**6, 3, "perf")


def build() -> Problem:
    return Problem(
        slug="distance_sums",
        title="Where to put the parameter server (rerooting)",
        difficulty="medium",
        summary="Tree DP twice: subtree sizes and sums bottom-up, then reroot top-down to get every node's total distance in O(n).",
        params=["n", "edges"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["trees", "tree DP", "rerooting"],
    )
