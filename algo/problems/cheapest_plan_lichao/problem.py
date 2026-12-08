import bisect
import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1000, "cpp": 10, "rust": 10}


def reference(ops):
    # offline: a Li Chao tree over the sorted distinct query points only (array-based, recursive)
    xs = sorted({op[1] for op in ops if op[0] == 1})
    if not xs:
        return []
    size = len(xs)
    tree = [None] * (4 * size)

    def val(f, i):
        return f[0] * xs[i] + f[1]

    def insert(node, lo, hi, f):
        while True:
            g = tree[node]
            if g is None:
                tree[node] = f
                return
            mid = (lo + hi) // 2
            if val(f, mid) < val(g, mid):
                tree[node], f = f, g
                g = tree[node]
            if lo == hi:
                return
            if val(f, lo) < val(g, lo):
                node, hi = 2 * node, mid
            elif val(f, hi) < val(g, hi):
                node, lo = 2 * node + 1, mid + 1
            else:
                return

    out = []
    for op in ops:
        if op[0] == 0:
            insert(1, 0, size - 1, (op[1], op[2]))
            continue
        i = bisect.bisect_left(xs, op[1])
        node, lo, hi, best = 1, 0, size - 1, None
        while True:
            g = tree[node]
            if g is not None:
                y = val(g, i)
                if best is None or y < best:
                    best = y
            if lo == hi:
                break
            mid = (lo + hi) // 2
            if i <= mid:
                node, hi = 2 * node, mid
            else:
                node, lo = 2 * node + 1, mid + 1
        out.append(best)
    return out


def _random(seed, count, name, small=False):
    rng = random.Random(seed)
    span_k, span_x, span_m = (5, 10, 30) if small else (10**6, 10**6, 10**12)
    ops = [[0, rng.randint(-span_k, span_k), rng.randint(-span_m, span_m)]]
    for _ in range(count - 1):
        if rng.random() < 0.5:
            ops.append([0, rng.randint(-span_k, span_k), rng.randint(-span_m, span_m)])
        else:
            ops.append([1, rng.randint(-span_x, span_x)])
    return {"_name": name, "ops": ops}


def functional_cases():
    return [
        {"_name": "example", "ops": [[0, 2, 0], [1, 3], [0, -1, 10], [1, 3], [1, 5], [0, 0, 6], [1, 5]]},
        {"_name": "one line", "ops": [[0, -3, 7], [1, -1000000], [1, 0], [1, 1000000]]},
        {"_name": "parallel lines", "ops": [[0, 5, 10], [0, 5, -2], [0, 5, 3], [1, 4], [1, -4]]},
        {"_name": "identical lines", "ops": [[0, 1, 1], [0, 1, 1], [1, 9]]},
        {"_name": "range ends", "ops": [[0, 1000000, -1000000000000], [0, -1000000, 1000000000000], [1, -1000000], [1, 1000000], [1, 0]]},
        {"_name": "wins on a tiny interval", "ops": [[0, 0, 0], [0, 1000, -1000001], [1, 999], [1, 1000], [1, 1001]]},
        _random(1, 60, "random small", small=True),
        _random(2, 5000, "random n=5000"),
    ]


def performance_case(seed: int = 0):
    return _random(seed, 100000, "perf")


def build() -> Problem:
    return Problem(
        slug="cheapest_plan_lichao",
        title="The cheapest compute plan for any job size",
        difficulty="hard",
        summary="A Li Chao tree: insert lines and ask for the lowest line at a point, each in O(log C), online.",
        params=["ops"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["li chao tree", "convex hull trick", "segment tree", "lines"],
    )
