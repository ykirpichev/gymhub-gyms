import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 45, "rust": 45}


def reference(n, edges, k):
    # small-to-large: each node keeps counts of node depths in its subtree (absolute depths from the root);
    # pairs meeting at w with depths d1, d2 satisfy d1 + d2 - 2·depth(w) <= k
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
    bags = [None] * n
    total = 0
    for w in reversed(order):
        bag = {depth[w]: 1}
        for c in adj[w]:
            if c == parent[w]:
                continue
            other = bags[c]
            bags[c] = None
            if len(other) > len(bag):
                bag, other = other, bag
            limit = k + 2 * depth[w]
            keys = sorted(bag)
            prefix, run = [], 0
            for key in keys:
                run += bag[key]
                prefix.append(run)
            import bisect
            for d, cnt in other.items():
                i = bisect.bisect_right(keys, limit - d)
                if i:
                    total += cnt * prefix[i - 1]
            for d, cnt in other.items():
                bag[d] = bag.get(d, 0) + cnt
        bags[w] = bag
    return total


def _tree(seed, n, chain_bias):
    rng = random.Random(seed)
    edges = [[v - 1 if rng.random() < chain_bias else rng.randrange(v), v] for v in range(1, n)]
    perm = list(range(n))
    rng.shuffle(perm)
    return [[perm[u], perm[v]] for u, v in edges]


def functional_cases():
    return [
        {"_name": "example", "n": 6, "edges": [[0, 1], [1, 2], [1, 3], [3, 4], [4, 5]], "k": 2},
        {"_name": "one host", "n": 1, "edges": [], "k": 1},
        {"_name": "two hosts", "n": 2, "edges": [[0, 1]], "k": 1},
        {"_name": "a path", "n": 50, "edges": [[i, i + 1] for i in range(49)], "k": 7},
        {"_name": "a star", "n": 30, "edges": [[0, i] for i in range(1, 30)], "k": 2},
        {"_name": "k beyond the diameter", "n": 40, "edges": _tree(1, 40, 0.3), "k": 40},
        {"_name": "k = 1", "n": 100, "edges": _tree(2, 100, 0.5), "k": 1},
        {"_name": "random small", "n": 60, "edges": _tree(3, 60, 0.5), "k": 4},
        {"_name": "random n=2000", "n": 2000, "edges": _tree(4, 2000, 0.8), "k": 25},
    ]


def performance_case(seed: int = 0):
    return {"_name": "perf", "n": 20000, "edges": _tree(seed, 20000, 0.85), "k": 40}


def build() -> Problem:
    return Problem(
        slug="close_pairs_centroid",
        title="How many host pairs are within k hops?",
        difficulty="hard",
        summary="Centroid decomposition: count tree paths of length at most k by splitting at centroids, O(n log² n).",
        params=["n", "edges", "k"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["trees", "centroid decomposition", "divide and conquer", "two pointers"],
    )
