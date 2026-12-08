import random
from collections import deque

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2500, "cpp": 90, "rust": 90}


def reference(n, links, source, sink, need):
    # successive shortest paths with SPFA (queue-based Bellman-Ford) on raw residual costs
    to, cap, cost, adj = [], [], [], [[] for _ in range(n)]
    for u, v, c, w in links:
        adj[u].append(len(to)); to.append(v); cap.append(c); cost.append(w)
        adj[v].append(len(to)); to.append(u); cap.append(0); cost.append(-w)
    flow = total = 0
    INF = float("inf")
    while flow < need:
        dist, via, queued = [INF] * n, [-1] * n, [False] * n
        dist[source] = 0
        queue = deque([source])
        while queue:
            u = queue.popleft()
            queued[u] = False
            for e in adj[u]:
                if cap[e] and dist[u] + cost[e] < dist[to[e]]:
                    dist[to[e]], via[to[e]] = dist[u] + cost[e], e
                    if not queued[to[e]]:
                        queued[to[e]] = True
                        queue.append(to[e])
        if dist[sink] == INF:
            break
        push, v = need - flow, sink
        while v != source:
            push = min(push, cap[via[v]])
            v = to[via[v] ^ 1]
        v = sink
        while v != source:
            cap[via[v]] -= push
            cap[via[v] ^ 1] += push
            v = to[via[v] ^ 1]
        flow += push
        total += push * dist[sink]
    return [flow, total]


def _random(seed, n, m, need, name):
    rng = random.Random(seed)
    links = []
    for _ in range(m):
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v:
            links.append([u, v, rng.randint(1, 100), rng.randint(0, 1000)])
    for i in range(n - 1):                  # a backbone so the sink is reachable
        links.append([i, i + 1, rng.randint(1, 30), rng.randint(200, 1000)])
    return {"_name": name, "n": n, "links": links, "source": 0, "sink": n - 1, "need": need}


def functional_cases():
    return [
        {"_name": "example", "n": 4, "links": [[0, 1, 2, 1], [0, 2, 3, 4], [1, 3, 3, 2], [2, 3, 2, 1], [1, 2, 2, 1]],
         "source": 0, "sink": 3, "need": 4},
        {"_name": "one link", "n": 2, "links": [[0, 1, 5, 7]], "source": 0, "sink": 1, "need": 3},
        {"_name": "unreachable", "n": 3, "links": [[0, 1, 5, 1]], "source": 0, "sink": 2, "need": 2},
        {"_name": "need beyond max flow", "n": 3, "links": [[0, 1, 4, 1], [1, 2, 3, 1], [0, 2, 1, 10]], "source": 0, "sink": 2, "need": 100},
        {"_name": "zero costs", "n": 3, "links": [[0, 1, 9, 0], [1, 2, 9, 0]], "source": 0, "sink": 2, "need": 5},
        {"_name": "parallel links", "n": 2, "links": [[0, 1, 2, 9], [0, 1, 3, 1], [0, 1, 1, 4]], "source": 0, "sink": 1, "need": 5},
        {"_name": "undo the first path", "n": 4, "links": [[0, 1, 1, 1], [1, 3, 1, 1], [0, 2, 1, 3], [2, 3, 1, 3], [1, 2, 1, 0], [2, 1, 1, 0]],
         "source": 0, "sink": 3, "need": 2},
        {"_name": "large need", "n": 2, "links": [[0, 1, 100, 3]] * 50, "source": 0, "sink": 1, "need": 1000000},
        _random(1, 12, 40, 30, "random small"),
        _random(2, 60, 500, 400, "random n=60"),
    ]


def performance_case(seed: int = 0):
    # many entry and exit points, so the answer needs many augmenting paths
    case = _random(seed, 300, 3000, 100000, "perf")
    rng = random.Random(seed + 7)
    for _ in range(40):
        case["links"].append([0, rng.randrange(1, 299), rng.randint(20, 100), rng.randint(0, 50)])
        case["links"].append([rng.randrange(1, 299), 299, rng.randint(20, 100), rng.randint(0, 50)])
    return case


def build() -> Problem:
    return Problem(
        slug="cheapest_replication_flow",
        title="Replicate a dataset at the least egress cost",
        difficulty="hard",
        summary="Min-cost flow by successive shortest paths: Dijkstra with Johnson potentials on the residual graph.",
        params=["n", "links", "source", "sink", "need"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "min-cost flow", "potentials", "dijkstra"],
    )
