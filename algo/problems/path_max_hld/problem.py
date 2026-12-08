import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 3000, "cpp": 90, "rust": 90}


def reference(n, edges, values, queries):
    # walk both endpoints up to their meeting point, using depths; values change in place
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    parent, depth, order = [-1] * n, [0] * n, [0]
    for u in order:
        for v in adj[u]:
            if v != parent[u]:
                parent[v], depth[v] = u, depth[u] + 1
                order.append(v)
    # sqrt jump pointers: up[v] = ancestor `block` levels up, top_max[v] = max over the nodes passed (excluding the target)
    block = max(1, int(n ** 0.5))
    val = list(values)
    up = [0] * n
    for v in order:
        a = v
        for _ in range(block):
            if a < 0:
                break
            a = parent[a]
        up[v] = a
    dirty = set()
    cache = {}

    def jump_max(v):                         # max of val over v and its next block-1 ancestors
        if v in cache:
            return cache[v]
        best, a = float("-inf"), v
        for _ in range(block):
            if a < 0:
                break
            best = max(best, val[a])
            a = parent[a]
        cache[v] = best
        return best

    out = []
    for kind, a, b in queries:
        if kind == 0:
            val[a] = b
            # invalidate cached blocks that contain a: its descendants within `block` levels; just clear all
            cache.clear()
            continue
        best = float("-inf")
        while depth[a] - depth[b] >= block or depth[b] - depth[a] >= block:
            if depth[a] < depth[b]:
                a, b = b, a
            best = max(best, jump_max(a))
            a = up[a]
        while a != b:
            if depth[a] < depth[b]:
                a, b = b, a
            best = max(best, val[a])
            a = parent[a]
        out.append(max(best, val[a]))
    return out


def _tree(seed, n, chain_bias):
    rng = random.Random(seed)
    edges = []
    for v in range(1, n):
        p = v - 1 if rng.random() < chain_bias else rng.randrange(v)
        edges.append([p, v])
    perm = list(range(n))
    rng.shuffle(perm)
    return [[perm[u], perm[v]] for u, v in edges]


def _case(seed, n, q, chain_bias, name, update_share=0.3):
    rng = random.Random(seed + 1000)
    edges = _tree(seed, n, chain_bias)
    values = [rng.randint(-10**9, 10**9) for _ in range(n)]
    queries = []
    for _ in range(q):
        if rng.random() < update_share:
            queries.append([0, rng.randrange(n), rng.randint(-10**9, 10**9)])
        else:
            queries.append([1, rng.randrange(n), rng.randrange(n)])
    return {"_name": name, "n": n, "edges": edges, "values": values, "queries": queries}


def functional_cases():
    return [
        {"_name": "example", "n": 6, "edges": [[0, 1], [0, 2], [1, 3], [1, 4], [2, 5]], "values": [5, 1, 7, 2, 9, 3],
         "queries": [[1, 3, 5], [0, 2, 0], [1, 3, 5], [1, 4, 4]]},
        {"_name": "one switch", "n": 1, "edges": [], "values": [-4], "queries": [[1, 0, 0], [0, 0, 3], [1, 0, 0]]},
        _case(1, 300, 300, 1.0, "a path"),
        {"_name": "a star", "n": 8, "edges": [[0, i] for i in range(1, 8)], "values": [0, 1, 2, 3, 4, 5, 6, 7],
         "queries": [[1, 3, 5], [1, 7, 1], [0, 0, 100], [1, 2, 6], [1, 4, 4]]},
        _case(2, 40, 60, 0.5, "random small", 0.4),
        _case(3, 2000, 2000, 0.7, "random n=2000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 50000, 50000, 0.9, "perf")


def build() -> Problem:
    return Problem(
        slug="path_max_hld",
        title="The hottest link on a route through the fabric",
        difficulty="hard",
        summary="Heavy-light decomposition: any tree path crosses O(log n) heavy chains, so a segment tree over chains answers path queries with updates.",
        params=["n", "edges", "values", "queries"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["trees", "heavy-light decomposition", "segment tree", "path queries"],
    )
