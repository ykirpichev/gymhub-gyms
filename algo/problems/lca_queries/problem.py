import random
from collections import deque

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 300, "rust": 300}


def reference(parent, queries):
    n = len(parent)
    root = parent.index(-1)
    children = [[] for _ in range(n)]
    for v, p in enumerate(parent):
        if p != -1:
            children[p].append(v)
    depth = [0] * n
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for c in children[u]:
            depth[c] = depth[u] + 1
            queue.append(c)
    up = [[root if p == -1 else p for p in parent]]
    for _ in range(max(1, max(depth).bit_length()) - 1):
        prev = up[-1]
        up.append([prev[p] for p in prev])
    levels = len(up)
    answers = []
    for a, b in queries:
        if depth[a] < depth[b]:
            a, b = b, a
        diff, k = depth[a] - depth[b], 0
        while diff:
            if diff & 1:
                a = up[k][a]
            diff >>= 1
            k += 1
        if a != b:
            for k in range(levels - 1, -1, -1):
                row = up[k]
                if row[a] != row[b]:
                    a, b = row[a], row[b]
            a = up[0][a]
        answers.append(a)
    return answers


def _random_tree(rng, n, spread):
    # Shuffled labels; each new node hangs under one of the last `spread` nodes: small spread = deep tree.
    labels = list(range(n))
    rng.shuffle(labels)
    parent = [-1] * n
    for i in range(1, n):
        parent[labels[i]] = labels[rng.randint(max(0, i - spread), i - 1)]
    return parent


def _case(seed, n, q, spread, name):
    rng = random.Random(seed)
    parent = _random_tree(rng, n, spread)
    queries = [[rng.randrange(n), rng.randrange(n)] for _ in range(q)]
    return {"_name": name, "parent": parent, "queries": queries}


def functional_cases():
    chain = list(range(-1, 9))  # 0 <- 1 <- 2 ... <- 9
    return [
        {"_name": "example", "parent": [-1, 0, 0, 1, 1, 2, 4], "queries": [[3, 6], [6, 5], [4, 6], [2, 2]]},
        {"_name": "one checkpoint", "parent": [-1], "queries": [[0, 0]]},
        {"_name": "root is not 0, parents with larger numbers", "parent": [3, 3, 0, -1, 2], "queries": [[4, 1], [4, 0], [2, 4], [1, 1], [3, 4]]},
        {"_name": "chain", "parent": chain, "queries": [[9, 4], [4, 9], [0, 9], [7, 7], [8, 9]]},
        {"_name": "star", "parent": [-1, 0, 0, 0, 0, 0], "queries": [[1, 2], [5, 0], [3, 4], [4, 4]]},
        {"_name": "no queries", "parent": [-1, 0], "queries": []},
        _case(1, 12, 30, 3, "random n=12"),
        _case(2, 200, 300, 5, "random n=200"),
        _case(3, 5000, 5000, 2, "deep n=5000"),
        _case(4, 5000, 5000, 5000, "bushy n=5000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 100_000, 100_000, 4, "perf")


def build() -> Problem:
    return Problem(
        slug="lca_queries",
        title="Common ancestors in a checkpoint lineage (LCA)",
        difficulty="medium",
        summary="Binary lifting: jump tables of 2^k-th ancestors answer each lowest-common-ancestor query in O(log n).",
        params=["parent", "queries"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["trees", "LCA", "binary lifting"],
    )
