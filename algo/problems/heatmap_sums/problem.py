import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2500, "cpp": 20, "rust": 20}


def reference(grid, queries):
    rows, cols = len(grid), len(grid[0])
    S = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows):
        above, here, g = S[i], S[i + 1], grid[i]
        running = 0
        for j in range(cols):
            running += g[j]
            here[j + 1] = above[j + 1] + running
    return [S[r2 + 1][c2 + 1] - S[r1][c2 + 1] - S[r2 + 1][c1] + S[r1][c1] for r1, c1, r2, c2 in queries]


def _case(seed, rows, cols, q, low, name):
    rng = random.Random(seed)
    grid = [[rng.randint(low, 255) for _ in range(cols)] for _ in range(rows)]
    queries = []
    for _ in range(q):
        a, b = rng.randrange(rows), rng.randrange(rows)
        c, d = rng.randrange(cols), rng.randrange(cols)
        queries.append([min(a, b), min(c, d), max(a, b), max(c, d)])
    return {"_name": name, "grid": grid, "queries": queries}


def functional_cases():
    return [
        {"_name": "example", "grid": [[1, 2, 3], [4, 5, 6], [7, 8, 9]], "queries": [[0, 0, 1, 1], [1, 1, 2, 2], [0, 0, 2, 2], [2, 0, 2, 2]]},
        {"_name": "one cell", "grid": [[5]], "queries": [[0, 0, 0, 0]]},
        {"_name": "one row", "grid": [[3, -1, 4, -1, 5]], "queries": [[0, 0, 0, 4], [0, 1, 0, 3], [0, 4, 0, 4]]},
        {"_name": "one column", "grid": [[2], [7], [1], [8]], "queries": [[0, 0, 3, 0], [1, 0, 2, 0]]},
        {"_name": "negative values", "grid": [[-1, -2], [-3, 4]], "queries": [[0, 0, 1, 1], [1, 0, 1, 1], [0, 1, 1, 1]]},
        _case(1, 7, 9, 20, -50, "random 7 x 9"),
        _case(2, 60, 80, 2000, 0, "random 60 x 80"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 600, 600, 200_000, 0, "perf")


def build() -> Problem:
    return Problem(
        slug="heatmap_sums",
        title="Rectangle sums over an attention heatmap",
        difficulty="medium",
        summary="Two-dimensional prefix sums and inclusion-exclusion: the total of any rectangle of a grid in O(1) after O(rows x cols) work.",
        params=["grid", "queries"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["prefix sums"],
    )
