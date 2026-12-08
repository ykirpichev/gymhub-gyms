import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 180, "rust": 180}


def reference(latency, queries):
    values = sorted(set(latency))
    rank = {v: i for i, v in enumerate(values)}
    m = len(values)
    left, right, cnt = [0], [0], [0]

    def insert(prev, lo, hi, x):
        new = len(cnt)
        left.append(left[prev]); right.append(right[prev]); cnt.append(cnt[prev] + 1)
        root = new
        while lo < hi:
            mid = (lo + hi) // 2
            if x <= mid:
                child = left[prev]
                nxt = len(cnt)
                left.append(left[child]); right.append(right[child]); cnt.append(cnt[child] + 1)
                left[new] = nxt
                prev, new, hi = child, nxt, mid
            else:
                child = right[prev]
                nxt = len(cnt)
                left.append(left[child]); right.append(right[child]); cnt.append(cnt[child] + 1)
                right[new] = nxt
                prev, new, lo = child, nxt, mid + 1
        return root

    roots = [0]
    for v in latency:
        roots.append(insert(roots[-1], 0, m - 1, rank[v]))
    out = []
    for l, r, k in queries:
        a, b = roots[l], roots[r + 1]
        lo, hi = 0, m - 1
        while lo < hi:
            mid = (lo + hi) // 2
            c = cnt[left[b]] - cnt[left[a]]
            if k <= c:
                a, b, hi = left[a], left[b], mid
            else:
                k -= c
                a, b, lo = right[a], right[b], mid + 1
        out.append(values[lo])
    return out


def _case(seed, n, q, low, high, name, min_len=1):
    rng = random.Random(seed)
    latency = [rng.randint(low, high) for _ in range(n)]
    queries = []
    for _ in range(q):
        length = rng.randint(min(min_len, n), n)
        l = rng.randint(0, n - length)
        r = l + length - 1
        queries.append([l, r, rng.randint(1, length)])
    return {"_name": name, "latency": latency, "queries": queries}


def functional_cases():
    return [
        {"_name": "example", "latency": [40, 12, 75, 12, 33, 90, 18], "queries": [[1, 4, 2], [0, 6, 4], [2, 6, 5], [5, 5, 1]]},
        {"_name": "one request", "latency": [7], "queries": [[0, 0, 1]]},
        {"_name": "all equal", "latency": [5, 5, 5, 5], "queries": [[0, 3, 1], [1, 2, 2], [0, 3, 4]]},
        {"_name": "first and last rank", "latency": [3, 1, 4, 1, 5, 9, 2, 6], "queries": [[0, 7, 1], [0, 7, 8], [2, 5, 1], [2, 5, 4], [3, 3, 1]]},
        {"_name": "negative values", "latency": [-3, 10, -7, 0, -3], "queries": [[0, 4, 2], [1, 3, 1], [0, 4, 5]]},
        _case(1, 12, 40, 0, 6, "random n=12, many duplicates"),
        _case(2, 500, 800, -1000, 1000, "random n=500"),
        _case(3, 5000, 3000, 1, 10**9, "random n=5000"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 50_000, 50_000, 1, 10**9, "perf", min_len=10_000)


def build() -> Problem:
    return Problem(
        slug="window_percentile_persistent",
        title="Percentiles of any window (persistent segment tree)",
        difficulty="hard",
        summary="One persistent segment tree version per prefix of the trace: subtract two versions and walk down to the k-th smallest value of any window.",
        params=["latency", "queries"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["data structures", "persistent segment tree", "order statistics"],
    )
