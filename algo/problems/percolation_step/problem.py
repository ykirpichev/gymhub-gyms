import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1500, "cpp": 30, "rust": 30}


def reference(n, opens):
    top, bottom = n * n, n * n + 1
    parent = list(range(n * n + 2))
    size = [1] * (n * n + 2)
    is_open = bytearray(n * n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]

    for step, (r, c) in enumerate(opens, start=1):
        cell = r * n + c
        is_open[cell] = 1
        if r == 0:
            union(cell, top)
        if r == n - 1:
            union(cell, bottom)
        if r > 0 and is_open[cell - n]:
            union(cell, cell - n)
        if r < n - 1 and is_open[cell + n]:
            union(cell, cell + n)
        if c > 0 and is_open[cell - 1]:
            union(cell, cell - 1)
        if c < n - 1 and is_open[cell + 1]:
            union(cell, cell + 1)
        if find(top) == find(bottom):
            return step
    return -1


def _random_case(seed, n, fraction, name):
    rng = random.Random(seed)
    cells = [[r, c] for r in range(n) for c in range(n)]
    rng.shuffle(cells)
    return {"_name": name, "n": n, "opens": cells[: max(1, int(len(cells) * fraction))]}


def functional_cases():
    return [
        {"_name": "example", "n": 3, "opens": [[0, 1], [2, 1], [1, 0], [1, 2], [1, 1]]},
        {"_name": "one cell", "n": 1, "opens": [[0, 0]]},
        {"_name": "no opens", "n": 2, "opens": []},
        {"_name": "a straight column", "n": 4, "opens": [[3, 2], [1, 2], [0, 2], [2, 2]]},
        {"_name": "never leaks", "n": 3, "opens": [[0, 0], [1, 0], [1, 1], [0, 2]]},
        {"_name": "diagonal staircase", "n": 3, "opens": [[0, 0], [1, 1], [2, 2]]},
        {"_name": "staircase with corners", "n": 3, "opens": [[0, 0], [1, 1], [2, 2], [1, 0], [2, 1]]},
        {"_name": "leaks on the last cell", "n": 2, "opens": [[0, 0], [1, 1], [0, 1]]},
        _random_case(1, 10, 1.0, "random n=10, all cells"),
        _random_case(2, 60, 0.5, "random n=60, half the cells"),
        _random_case(3, 60, 1.0, "random n=60, all cells"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 400, 1.0, "perf")


def build() -> Problem:
    return Problem(
        slug="percolation_step",
        title="When does the cold plate leak?",
        difficulty="medium",
        summary="Union-find with two virtual sites: report the first moment an open path joins the top row to the bottom row.",
        params=["n", "opens"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["union-find", "connectivity", "grids"],
    )
