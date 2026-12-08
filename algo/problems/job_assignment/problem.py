import itertools
import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 8000, "cpp": 140, "rust": 140}


def reference(cost):
    # brute force for tiny inputs; otherwise shortest augmenting paths with every column scan vectorised in numpy
    import numpy as np

    n = len(cost)
    if n <= 6:
        return min(sum(cost[i][p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
    INF = 10**18
    C = np.array(cost, dtype=np.int64)
    u = np.zeros(n + 1, dtype=np.int64)
    v = np.zeros(n + 1, dtype=np.int64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, INF, dtype=np.int64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            cur = C[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            masked = np.where(free, minv[1:], INF)
            j1 = int(np.argmin(masked)) + 1
            delta = masked[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    return int(sum(cost[p[j] - 1][j - 1] for j in range(1, n + 1)))


def _random(seed, n, top, name):
    rng = random.Random(seed)
    return {"_name": name, "cost": [[rng.randint(0, top) for _ in range(n)] for _ in range(n)]}


def functional_cases():
    return [
        {"_name": "example", "cost": [[4, 1, 3], [2, 0, 5], [3, 2, 2]]},
        {"_name": "one job", "cost": [[7]]},
        {"_name": "all equal", "cost": [[5] * 4 for _ in range(4)]},
        {"_name": "greedy loses", "cost": [[1, 2, 100], [1, 100, 100], [100, 3, 4]]},
        {"_name": "zero diagonal", "cost": [[0 if i == j else 9 for j in range(5)] for i in range(5)]},
        _random(1, 6, 9, "random 6x6"),
        _random(2, 20, 1000, "random 20x20"),
        _random(3, 60, 10**6, "random 60x60"),
    ]


def performance_case(seed: int = 0):
    # cost i·j with rows and columns shuffled: many potential shifts per added row
    rng = random.Random(seed)
    n = 300
    rows, cols = list(range(n)), list(range(n))
    rng.shuffle(rows)
    rng.shuffle(cols)
    return {"_name": "perf", "cost": [[rows[i] * cols[j] for j in range(n)] for i in range(n)]}


def build() -> Problem:
    return Problem(
        slug="job_assignment",
        title="One training job per node at the least cost",
        difficulty="hard",
        summary="The Hungarian algorithm: the cheapest perfect assignment in an n×n cost matrix in O(n^3), with dual potentials.",
        params=["cost"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["assignment", "hungarian algorithm", "matching", "duality"],
    )
