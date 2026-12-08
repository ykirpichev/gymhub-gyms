import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 600, "cpp": 50, "rust": 50}


def reference(mem, queries):
    table = [mem]
    half = 1
    while 2 * half <= len(mem):
        prev = table[-1]
        table.append(list(map(max, prev[:-half], prev[half:])))
        half *= 2
    out = []
    for l, r in queries:
        k = (r - l + 1).bit_length() - 1
        row = table[k]
        a, b = row[l], row[r - (1 << k) + 1]
        out.append(a if a > b else b)
    return out


def _case(seed, n, q, low, high, name):
    rng = random.Random(seed)
    mem = [rng.randint(low, high) for _ in range(n)]
    queries = []
    for _ in range(q):
        l = rng.randrange(n)
        queries.append([l, rng.randint(l, n - 1)])
    return {"_name": name, "mem": mem, "queries": queries}


def functional_cases():
    return [
        {"_name": "example", "mem": [3, 9, 4, 4, 7, 1, 8, 2], "queries": [[2, 5], [0, 7], [5, 5], [3, 6]]},
        {"_name": "one step", "mem": [5], "queries": [[0, 0], [0, 0]]},
        {"_name": "power-of-two lengths and one less", "mem": [1, 2, 3, 4, 5, 6, 7, 8, 9], "queries": [[0, 7], [0, 6], [1, 8], [0, 8], [4, 7], [2, 4]]},
        {"_name": "decreasing", "mem": [9, 8, 7, 6, 5, 4], "queries": [[1, 5], [3, 4], [0, 0]]},
        {"_name": "negative values", "mem": [-4, -9, -1, -7], "queries": [[0, 1], [1, 3], [1, 1]]},
        {"_name": "no queries", "mem": [1, 2], "queries": []},
        _case(1, 13, 40, 0, 9, "random n=13"),
        _case(2, 1000, 2000, -10**9, 10**9, "random n=1000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 200_000, 200_000, 0, 80 * 2**30, "perf")


def build() -> Problem:
    return Problem(
        slug="window_peak_sparse_table",
        title="Peak memory in any window (sparse table)",
        difficulty="medium",
        summary="A sparse table of power-of-two windows answers each static range-maximum query with two overlapping lookups, O(1) per query.",
        params=["mem", "queries"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["data structures", "sparse table", "range queries"],
    )
