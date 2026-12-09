import bisect
import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 3000, "cpp": 120, "rust": 120}

MASK = (1 << 64) - 1


def _mix(x):
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def reference(ops, v):
    # sorted positions rebuilt after each membership change
    owner = {}
    positions, dirty, out = [], False, []
    for op in ops:
        if op[0] == 0:
            for j in range(v):
                owner[_mix(op[1] * 1024 + j)] = op[1]
            dirty = True
        elif op[0] == 1:
            for j in range(v):
                del owner[_mix(op[1] * 1024 + j)]
            dirty = True
        else:
            if dirty:
                positions, dirty = sorted(owner), False
            if not positions:
                out.append(-1)
                continue
            i = bisect.bisect_left(positions, _mix(op[1]))
            out.append(owner[positions[i] if i < len(positions) else positions[0]])
    return out


def _random(seed, n_ops, max_nodes, v, name, p_change=0.02):
    rng = random.Random(seed)
    live, ops = [], []
    for _ in range(n_ops):
        r = rng.random()
        if r < p_change and len(live) < max_nodes or not live and r < 0.5:
            u = rng.randrange(2**40)
            while u in live:
                u = rng.randrange(2**40)
            live.append(u)
            ops.append([0, u])
        elif r < p_change * 1.4 and live:
            u = live.pop(rng.randrange(len(live)))
            ops.append([1, u])
        else:
            ops.append([2, rng.randrange(2**62)])
    return {"_name": name, "ops": ops, "v": v}


def functional_cases():
    return [
        {"_name": "example", "ops": [[2, 1], [0, 1], [0, 2], [2, 1], [2, 2], [2, 3], [1, 1], [2, 1], [2, 2], [2, 3]], "v": 3},
        {"_name": "one node", "ops": [[0, 5], [2, 0], [2, 1], [2, 2**62 - 1]], "v": 1},
        {"_name": "back to empty", "ops": [[0, 3], [2, 4], [1, 3], [2, 4]], "v": 4},
        {"_name": "re-added node", "ops": [[0, 1], [0, 2], [1, 1], [0, 1], [2, 10], [2, 11], [2, 12]], "v": 5},
        _random(1, 400, 10, 2, "random, v = 2"),
        _random(2, 5000, 40, 20, "random, v = 20", p_change=0.05),
    ]


def performance_case(seed: int = 0):
    return _random(seed, 200000, 300, 100, "perf", p_change=0.0025)


def build() -> Problem:
    return Problem(
        slug="consistent_hash_ring",
        title="Route cache keys to shards as nodes come and go",
        difficulty="medium",
        summary="Consistent hashing with virtual nodes: a sorted ring of hash points, so adding or removing a node moves only about 1/n of the keys.",
        params=["ops", "v"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["consistent hashing", "ordered map", "binary search", "sharding"],
    )
