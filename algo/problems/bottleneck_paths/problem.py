import random
from collections import deque

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2500, "cpp": 160, "rust": 160}


def reference(n, links, queries):
    parent_uf = list(range(n))

    def find(x):
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    adj = [[] for _ in range(n)]
    for u, v, b in sorted(links, key=lambda e: -e[2]):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent_uf[ru] = rv
            adj[u].append((v, b))
            adj[v].append((u, b))
    comp = [-1] * n
    depth = [0] * n
    up0 = list(range(n))
    low0 = [float("inf")] * n
    for root in range(n):
        if comp[root] != -1:
            continue
        comp[root] = root
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for v, b in adj[u]:
                if comp[v] == -1:
                    comp[v] = root
                    depth[v] = depth[u] + 1
                    up0[v], low0[v] = u, b
                    queue.append(v)
    up, low = [up0], [low0]
    for _ in range(max(1, max(depth).bit_length()) - 1):
        pu, pl = up[-1], low[-1]
        up.append([pu[pu[v]] for v in range(n)])
        low.append([min(pl[v], pl[pu[v]]) for v in range(n)])
    levels = len(up)
    answers = []
    for a, b in queries:
        if comp[a] != comp[b]:
            answers.append(-1)
            continue
        best = float("inf")
        if depth[a] < depth[b]:
            a, b = b, a
        diff, k = depth[a] - depth[b], 0
        while diff:
            if diff & 1:
                best = min(best, low[k][a])
                a = up[k][a]
            diff >>= 1
            k += 1
        if a != b:
            for k in range(levels - 1, -1, -1):
                if up[k][a] != up[k][b]:
                    best = min(best, low[k][a], low[k][b])
                    a, b = up[k][a], up[k][b]
            best = min(best, low0[a], low0[b])
        answers.append(best)
    return answers


def _queries(rng, n, q):
    out = []
    while len(out) < q:
        a, b = rng.randrange(n), rng.randrange(n)
        if a != b:
            out.append([a, b])
    return out


def _case(seed, n, m, q, max_b, name, local=None):
    rng = random.Random(seed)
    links = []
    for _ in range(m):
        u = rng.randrange(n)
        v = rng.randrange(n) if local is None else min(n - 1, u + rng.randint(0, local))
        links.append([u, v, rng.randint(1, max_b)])
    return {"_name": name, "n": n, "links": links, "queries": _queries(rng, n, q)}


def functional_cases():
    return [
        {"_name": "example", "n": 5, "links": [[0, 1, 4], [1, 2, 2], [0, 2, 7], [2, 3, 5], [1, 3, 9]], "queries": [[0, 3], [1, 2], [3, 4]]},
        {"_name": "one link", "n": 2, "links": [[1, 0, 6]], "queries": [[0, 1], [1, 0]]},
        {"_name": "no links", "n": 3, "links": [], "queries": [[0, 2]]},
        {"_name": "parallel links and a self-loop", "n": 3, "links": [[0, 1, 3], [0, 1, 8], [1, 1, 100], [1, 2, 2]], "queries": [[0, 1], [0, 2]]},
        {"_name": "chain", "n": 6, "links": [[0, 1, 9], [1, 2, 3], [2, 3, 8], [3, 4, 7], [4, 5, 6]], "queries": [[0, 5], [5, 2], [3, 5], [0, 1]]},
        {"_name": "ties", "n": 4, "links": [[0, 1, 5], [1, 2, 5], [2, 3, 5], [3, 0, 5]], "queries": [[0, 2], [1, 3]]},
        _case(1, 8, 10, 20, 9, "random n=8"),
        _case(2, 60, 80, 100, 50, "random n=60, some components"),
        _case(3, 3000, 6000, 3000, 10**6, "long thin graph n=3000", local=3),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 50_000, 150_000, 50_000, 10**9, "perf", local=20)


def build() -> Problem:
    return Problem(
        slug="bottleneck_paths",
        title="Widest route between hosts (bottleneck paths)",
        difficulty="hard",
        summary="A maximum spanning forest keeps every widest route; binary lifting with path minima answers each query in O(log n).",
        params=["n", "links", "queries"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["trees", "spanning trees", "binary lifting"],
    )
