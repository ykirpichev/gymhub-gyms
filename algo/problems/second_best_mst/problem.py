import random
from collections import deque

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 160, "rust": 160}
NEG = float("-inf")


def _top2(a1, a2, b1, b2):
    m1 = a1 if a1 > b1 else b1
    m2 = a2 if a2 > b2 else b2
    if a1 != m1 and a1 > m2:
        m2 = a1
    if b1 != m1 and b1 > m2:
        m2 = b1
    return m1, m2


def reference(n, edges):
    uf = list(range(n))

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    order = sorted(range(len(edges)), key=lambda i: edges[i][2])
    in_tree = [False] * len(edges)
    adj = [[] for _ in range(n)]
    cost = taken = 0
    for i in order:
        u, v, w = edges[i]
        ru, rv = find(u), find(v)
        if ru != rv:
            uf[ru] = rv
            in_tree[i] = True
            adj[u].append((v, w))
            adj[v].append((u, w))
            cost += w
            taken += 1
    if taken != n - 1:
        return -1
    depth = [0] * n
    up0 = list(range(n))
    hi0, lo0 = [NEG] * n, [NEG] * n
    seen = [False] * n
    seen[0] = True
    queue = deque([0])
    while queue:
        u = queue.popleft()
        for v, w in adj[u]:
            if not seen[v]:
                seen[v] = True
                depth[v] = depth[u] + 1
                up0[v], hi0[v] = u, w
                queue.append(v)
    up, hi, lo = [up0], [hi0], [lo0]
    for _ in range(max(1, max(depth).bit_length()) - 1):
        pu, ph, pl = up[-1], hi[-1], lo[-1]
        nu, nh, nl = [0] * n, [0] * n, [0] * n
        for v in range(n):
            mid = pu[v]
            nu[v] = pu[mid]
            nh[v], nl[v] = _top2(ph[v], pl[v], ph[mid], pl[mid])
        up.append(nu); hi.append(nh); lo.append(nl)
    levels = len(up)

    def path_top2(a, b):
        m1 = m2 = NEG
        if depth[a] < depth[b]:
            a, b = b, a
        diff, k = depth[a] - depth[b], 0
        while diff:
            if diff & 1:
                m1, m2 = _top2(m1, m2, hi[k][a], lo[k][a])
                a = up[k][a]
            diff >>= 1
            k += 1
        if a != b:
            for k in range(levels - 1, -1, -1):
                if up[k][a] != up[k][b]:
                    m1, m2 = _top2(m1, m2, hi[k][a], lo[k][a])
                    m1, m2 = _top2(m1, m2, hi[k][b], lo[k][b])
                    a, b = up[k][a], up[k][b]
            m1, m2 = _top2(m1, m2, hi0[a], lo0[a])
            m1, m2 = _top2(m1, m2, hi0[b], lo0[b])
        return m1, m2

    best = None
    for i, (u, v, w) in enumerate(edges):
        if in_tree[i] or u == v:
            continue
        m1, m2 = path_top2(u, v)
        drop = m1 if m1 < w else m2
        if drop != NEG and (best is None or w - drop < best):
            best = w - drop
    return -1 if best is None else cost + best


def _connected(seed, n, m, low, high, name, spread=None):
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    edges = [[order[i], order[rng.randrange(max(0, i - (spread or i)), i)], rng.randint(low, high)] for i in range(1, n)]  # a random tree, deep when spread is small
    while len(edges) < m:
        edges.append([rng.randrange(n), rng.randrange(n), rng.randint(low, high)])
    rng.shuffle(edges)
    return {"_name": name, "n": n, "edges": edges}


def functional_cases():
    return [
        {"_name": "example", "n": 4, "edges": [[0, 1, 1], [1, 2, 2], [2, 3, 3], [0, 2, 2], [1, 3, 5]]},
        {"_name": "one site", "n": 1, "edges": []},
        {"_name": "one site with a self-loop", "n": 1, "edges": [[0, 0, 4]]},
        {"_name": "a tree has no alternative", "n": 4, "edges": [[0, 1, 3], [1, 2, 1], [1, 3, 2]]},
        {"_name": "disconnected", "n": 4, "edges": [[0, 1, 1], [2, 3, 1], [0, 1, 2]]},
        {"_name": "all ties", "n": 3, "edges": [[0, 1, 4], [1, 2, 4], [0, 2, 4]]},
        {"_name": "parallel edges", "n": 2, "edges": [[0, 1, 5], [1, 0, 5], [0, 1, 8]]},
        {"_name": "equal max on the path, so drop the next one", "n": 3, "edges": [[0, 1, 5], [1, 2, 2], [0, 2, 5]]},
        {"_name": "negative costs", "n": 4, "edges": [[0, 1, -5], [1, 2, -1], [2, 3, 0], [3, 0, -2], [1, 3, 4]]},
        _connected(1, 8, 14, 1, 5, "random n=8, many ties"),
        _connected(2, 40, 90, -20, 20, "random n=40"),
        _connected(3, 3000, 9000, 1, 30, "deep random n=3000, ties", spread=3),
    ]


def performance_case(seed: int = 0):
    return _connected(seed, 30_000, 90_000, 1, 1000, "perf", spread=5)


def build() -> Problem:
    return Problem(
        slug="second_best_mst",
        title="A backup spanning tree (second-best MST)",
        difficulty="hard",
        summary="Swap one non-tree edge into the MST and drop the heaviest tree edge on its cycle: path maxima with binary lifting, strictly larger.",
        params=["n", "edges"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["trees", "minimum spanning tree", "binary lifting"],
    )
