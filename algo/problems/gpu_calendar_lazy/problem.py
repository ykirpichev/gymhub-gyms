import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 3000, "cpp": 60, "rust": 60}


def reference(n, ops):
    size = 4 * n
    mx = [0] * size
    sm = [0] * size
    lz = [0] * size
    out = []

    def apply(i, lo, hi, x):
        mx[i] += x
        sm[i] += x * (hi - lo + 1)
        lz[i] += x

    def push(i, lo, mid, hi):
        if lz[i]:
            apply(2 * i, lo, mid, lz[i])
            apply(2 * i + 1, mid + 1, hi, lz[i])
            lz[i] = 0

    def update(i, lo, hi, l, r, x):
        if l <= lo and hi <= r:
            apply(i, lo, hi, x)
            return
        mid = (lo + hi) // 2
        push(i, lo, mid, hi)
        if l <= mid:
            update(2 * i, lo, mid, l, r, x)
        if r > mid:
            update(2 * i + 1, mid + 1, hi, l, r, x)
        mx[i] = max(mx[2 * i], mx[2 * i + 1])
        sm[i] = sm[2 * i] + sm[2 * i + 1]

    def query(i, lo, hi, l, r):
        if l <= lo and hi <= r:
            return mx[i], sm[i]
        mid = (lo + hi) // 2
        push(i, lo, mid, hi)
        if r <= mid:
            return query(2 * i, lo, mid, l, r)
        if l > mid:
            return query(2 * i + 1, mid + 1, hi, l, r)
        m1, s1 = query(2 * i, lo, mid, l, r)
        m2, s2 = query(2 * i + 1, mid + 1, hi, l, r)
        return (m1 if m1 > m2 else m2), s1 + s2

    for op in ops:
        if op[0] == "add":
            update(1, 0, n - 1, op[1], op[2], op[3])
        else:
            m, s = query(1, 0, n - 1, op[1], op[2])
            out.append(m if op[0] == "max" else s)
    return out


def _stream(seed, n, m, max_x, name):
    rng = random.Random(seed)
    ops = []
    for _ in range(m):
        l = rng.randrange(n)
        r = rng.randint(l, n - 1)
        kind = rng.random()
        if kind < 0.45:
            ops.append(["add", l, r, rng.randint(-max_x // 3, max_x)])
        elif kind < 0.75:
            ops.append(["max", l, r])
        else:
            ops.append(["sum", l, r])
    return {"_name": name, "n": n, "ops": ops}


def functional_cases():
    return [
        {"_name": "example", "n": 6, "ops": [["add", 1, 3, 4], ["add", 2, 5, 2], ["max", 0, 1], ["sum", 1, 4], ["add", 0, 2, -1], ["max", 0, 5], ["sum", 0, 0]]},
        {"_name": "one hour", "n": 1, "ops": [["max", 0, 0], ["add", 0, 0, 3], ["add", 0, 0, 4], ["sum", 0, 0], ["max", 0, 0]]},
        {"_name": "whole range", "n": 7, "ops": [["add", 0, 6, 2], ["add", 0, 6, 1], ["sum", 0, 6], ["max", 0, 6], ["sum", 3, 3]]},
        {"_name": "nested updates then point queries", "n": 9, "ops": [["add", 0, 8, 1], ["add", 2, 6, 1], ["add", 4, 4, 1], ["max", 4, 4], ["max", 3, 3], ["max", 0, 1], ["sum", 3, 5]]},
        {"_name": "negative bookings", "n": 5, "ops": [["add", 1, 3, -5], ["max", 1, 3], ["max", 0, 4], ["sum", 0, 4]]},
        _stream(1, 10, 60, 9, "random n=10"),
        _stream(2, 1000, 3000, 100, "random n=1000"),
    ]


def performance_case(seed: int = 0):
    return _stream(seed, 50_000, 50_000, 1000, "perf")


def build() -> Problem:
    return Problem(
        slug="gpu_calendar_lazy",
        title="GPU reservation calendar (lazy segment tree)",
        difficulty="hard",
        summary="A segment tree with lazy propagation: add to a range of hours, then ask for the peak and the total over any range, each in O(log n).",
        params=["n", "ops"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["data structures", "segment tree", "lazy propagation"],
    )
