import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 3000, "cpp": 16, "rust": 16}


def reference(energy):
    rows, cols = len(energy), len(energy[0])
    dist = list(energy[0])
    parent = []
    for r in range(1, rows):
        row = energy[r]
        new, came = [0] * cols, [0] * cols
        for c in range(cols):
            p = c
            if c > 0 and dist[c - 1] < dist[p]:
                p = c - 1
            if c + 1 < cols and dist[c + 1] < dist[p]:
                p = c + 1
            new[c] = row[c] + dist[p]
            came[c] = p
        dist = new
        parent.append(came)
    c = min(range(cols), key=dist.__getitem__)
    seam = [c]
    for came in reversed(parent):
        c = came[c]
        seam.append(c)
    return seam[::-1]


def compare(got, want, case):
    grid = case["energy"]
    rows, cols = len(grid), len(grid[0])
    if not isinstance(got, (list, tuple)) or len(got) != rows:
        raise AssertionError(f"expected {rows} column indices, one per row, got {str(got)[:80]}")
    for r, c in enumerate(got):
        if not isinstance(c, int) or isinstance(c, bool) or not 0 <= c < cols:
            raise AssertionError(f"row {r}: column {c!r} is not in 0..{cols - 1}")
        if r and abs(c - got[r - 1]) > 1:
            raise AssertionError(f"rows {r - 1} and {r}: columns {got[r - 1]} and {c} are not adjacent")
    total = sum(grid[r][c] for r, c in enumerate(got))
    best = sum(grid[r][c] for r, c in enumerate(want))
    if total != best:
        raise AssertionError(f"your seam's energy is {total}; the lowest is {best}")


def _random_case(seed, rows, cols, top, name):
    rng = random.Random(seed)
    return {"_name": name, "energy": [[rng.randint(0, top) for _ in range(cols)] for _ in range(rows)]}


def functional_cases():
    return [
        {"_name": "example", "energy": [[5, 1, 4], [3, 9, 2], [7, 1, 6]]},
        {"_name": "one row", "energy": [[4, 2, 7, 2]]},
        {"_name": "one column", "energy": [[3], [1], [4]]},
        {"_name": "two columns", "energy": [[1, 2], [5, 1], [1, 9]]},
        {"_name": "greedy loses", "energy": [[1, 2, 9], [9, 9, 1], [9, 9, 1], [9, 9, 1]]},
        {"_name": "all ties", "energy": [[0] * 5 for _ in range(4)]},
        _random_case(1, 10, 12, 9, "random 10x12"),
        _random_case(2, 80, 80, 10000, "random 80x80"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 700, 700, 10000, "perf")


def build() -> Problem:
    return Problem(
        slug="min_energy_seam",
        title="Trim a feature map by one column",
        difficulty="medium",
        summary="Seam carving: the cheapest top-to-bottom path through a grid by dynamic programming, then the path itself.",
        params=["energy"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["dynamic programming", "grid", "shortest path", "dag"],
        compare=compare,
    )
