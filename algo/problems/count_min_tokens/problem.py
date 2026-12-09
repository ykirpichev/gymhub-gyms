import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 3000, "cpp": 20, "rust": 20}

MASK = (1 << 64) - 1


def _mix(x):
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def reference(ops, d, w, conservative):
    # flat counters, one dict per row (only touched cells exist)
    rows = [dict() for _ in range(d)]
    out = []
    for op in ops:
        base = _mix(op[1])
        cells = [_mix((base + r) & MASK) % w for r in range(d)]
        est = min(rows[r].get(cells[r], 0) for r in range(d))
        if op[0] == 1:
            out.append(est)
        elif conservative:
            for r in range(d):
                rows[r][cells[r]] = max(rows[r].get(cells[r], 0), est + op[2])
        else:
            for r in range(d):
                rows[r][cells[r]] = rows[r].get(cells[r], 0) + op[2]
    return out


def _random(seed, n, vocab, d, w, cons, name):
    rng = random.Random(seed)
    weights = [1 / (i + 1) for i in range(vocab)]
    ids = [rng.randrange(2**62) for _ in range(vocab)]
    hot = rng.choices(ids, weights=weights, k=n)
    ops = []
    for i in range(n):
        x = hot[i] if rng.random() < 0.9 else rng.randrange(2**62)
        ops.append([0, x, rng.randint(1, 1000)] if rng.random() < 2 / 3 else [1, x])
    return {"_name": name, "ops": ops, "d": d, "w": w, "conservative": cons}


EX = [[0, 8, 1], [0, 15, 4], [0, 10, 1], [0, 8, 2], [1, 8], [1, 15], [1, 10]]


def functional_cases():
    return [
        {"_name": "example", "ops": EX, "d": 2, "w": 4, "conservative": 0},
        {"_name": "example, conservative", "ops": EX, "d": 2, "w": 4, "conservative": 1},
        {"_name": "w = 1", "ops": [[0, 1, 5], [0, 2, 7], [1, 1], [1, 3]], "d": 3, "w": 1, "conservative": 0},
        {"_name": "w = 1, conservative", "ops": [[0, 1, 5], [0, 2, 7], [1, 1], [1, 3]], "d": 3, "w": 1, "conservative": 1},
        {"_name": "d = 1", "ops": [[0, 10, 1], [0, 11, 1], [0, 12, 1], [1, 10], [1, 13]], "d": 1, "w": 2, "conservative": 0},
        {"_name": "unseen items", "ops": [[1, 0], [1, 2**62 - 1]], "d": 4, "w": 64, "conservative": 1},
        _random(1, 3000, 200, 3, 64, 0, "zipf 3000, plain"),
        _random(2, 3000, 200, 3, 64, 1, "zipf 3000, conservative"),
        _random(3, 30000, 5000, 5, 1024, 1, "zipf 30000"),
    ]


def performance_case(seed: int = 0):
    return _random(seed, 150000, 50000, 5, 2**14, 1, "perf")


def build() -> Problem:
    return Problem(
        slug="count_min_tokens",
        title="Approximate token counts in fixed memory",
        difficulty="medium",
        summary="The count-min sketch: d rows of w counters estimate any item's count, never below the truth, with error about e·n/w.",
        params=["ops", "d", "w", "conservative"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["count-min sketch", "streaming", "hashing", "sketch"],
    )
