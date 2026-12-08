import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1000, "cpp": 25, "rust": 25}


def reference(n, ops):
    tree = [0] * (n + 1)
    total = 0
    top = 1 << (n.bit_length() - 1)
    out = []
    for op in ops:
        kind = op[0]
        if kind == "add":
            i, d = op[1] + 1, op[2]
            total += d
            while i <= n:
                tree[i] += d
                i += i & -i
        elif kind == "sum":
            l, r = op[1], op[2] + 1
            s = 0
            while r > 0:
                s += tree[r]
                r -= r & -r
            while l > 0:
                s -= tree[l]
                l -= l & -l
            out.append(s)
        else:
            k = op[1]
            if k > total:
                out.append(-1)
                continue
            pos, step = 0, top
            while step:
                nxt = pos + step
                if nxt <= n and tree[nxt] < k:
                    pos = nxt
                    k -= tree[nxt]
                step >>= 1
            out.append(pos)
    return out


def _stream(seed, n, m, max_d, name):
    rng = random.Random(seed)
    counts = [0] * n
    total = 0
    ops = []
    for _ in range(m):
        r = rng.random()
        if r < 0.45:
            i = rng.randrange(n)
            d = rng.randint(-counts[i], max_d)
            counts[i] += d
            total += d
            ops.append(["add", i, d])
        elif r < 0.75:
            l = rng.randrange(n)
            ops.append(["sum", l, rng.randint(l, n - 1)])
        else:
            ops.append(["find", rng.randint(1, max(1, total + total // 10 + 1))])
    return {"_name": name, "n": n, "ops": ops}


def functional_cases():
    return [
        {"_name": "example", "n": 5, "ops": [["add", 1, 3], ["add", 3, 4], ["sum", 0, 2], ["find", 3], ["find", 4], ["add", 1, -2], ["find", 2], ["sum", 1, 4], ["find", 6]]},
        {"_name": "one shard", "n": 1, "ops": [["find", 1], ["add", 0, 2], ["find", 2], ["find", 3], ["sum", 0, 0]]},
        {"_name": "first and last shard", "n": 6, "ops": [["add", 0, 1], ["add", 5, 1], ["find", 1], ["find", 2], ["sum", 0, 5], ["sum", 1, 4]]},
        {"_name": "n is a power of two", "n": 8, "ops": [["add", 7, 5], ["find", 5], ["find", 1], ["add", 3, 1], ["find", 1], ["find", 2]]},
        {"_name": "emptied shard", "n": 4, "ops": [["add", 2, 3], ["add", 2, -3], ["find", 1], ["add", 3, 1], ["find", 1], ["sum", 2, 2]]},
        _stream(1, 7, 40, 5, "random n=7"),
        _stream(2, 100, 400, 50, "random n=100"),
        _stream(3, 5000, 20_000, 1000, "random n=5000"),
    ]


def performance_case(seed: int = 0):
    return _stream(seed, 100_000, 150_000, 10**6, "perf")


def build() -> Problem:
    return Problem(
        slug="shard_load_fenwick",
        title="Shard load with a Fenwick tree",
        difficulty="medium",
        summary="A binary indexed tree: point updates, range sums and \"which shard holds the k-th token\" by descending the tree, each in O(log n).",
        params=["n", "ops"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["data structures", "Fenwick tree", "prefix sums"],
    )
