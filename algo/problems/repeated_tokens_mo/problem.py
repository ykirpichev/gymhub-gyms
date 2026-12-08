import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 6000, "cpp": 60, "rust": 60}


def reference(tokens, queries):
    # offline sweep over r with a Fenwick tree: a token repeats in [l, r] iff its second-to-last occurrence
    # up to r is at position >= l; keep one mark per token at that position
    n = len(tokens)
    tree = [0] * (n + 1)

    def add(i, d):
        i += 1
        while i <= n:
            tree[i] += d
            i += i & -i

    def prefix(i):                       # sum of marks at positions < i
        s = 0
        while i > 0:
            s += tree[i]
            i -= i & -i
        return s

    by_r = {}
    for idx, (l, r) in enumerate(queries):
        by_r.setdefault(r, []).append(idx)
    last, second = {}, {}
    out = [0] * len(queries)
    for r, t in enumerate(tokens):
        if t in second:
            add(second[t], -1)
        if t in last:
            second[t] = last[t]
            add(second[t], 1)
        last[t] = r
        for idx in by_r.get(r, ()):
            l = queries[idx][0]
            out[idx] = prefix(r + 1) - prefix(l)
    return out


def _random(seed, n, q, vocab, name, zipf=False):
    rng = random.Random(seed)
    if zipf:
        weights = [1 / (i + 1) for i in range(vocab)]
        tokens = rng.choices(range(vocab), weights=weights, k=n)
    else:
        tokens = [rng.randrange(vocab) for _ in range(n)]
    queries = []
    for _ in range(q):
        a, b = rng.randrange(n), rng.randrange(n)
        queries.append([min(a, b), max(a, b)])
    return {"_name": name, "tokens": tokens, "queries": queries}


def functional_cases():
    return [
        {"_name": "example", "tokens": [7, 3, 7, 9, 3, 3, 1], "queries": [[0, 2], [1, 5], [0, 6], [3, 3]]},
        {"_name": "one token", "tokens": [5], "queries": [[0, 0]]},
        {"_name": "all the same", "tokens": [2] * 10, "queries": [[0, 0], [0, 1], [3, 9]]},
        {"_name": "all distinct", "tokens": list(range(20)), "queries": [[0, 19], [5, 6]]},
        {"_name": "nested windows", "tokens": [1, 2, 1, 2, 3, 3, 1], "queries": [[0, 6], [1, 5], [2, 4], [3, 3]]},
        _random(1, 40, 40, 6, "random small"),
        _random(2, 2000, 2000, 300, "random n=2000", zipf=True),
    ]


def performance_case(seed: int = 0):
    return _random(seed, 50000, 50000, 100000, "perf", zipf=True)


def build() -> Problem:
    return Problem(
        slug="repeated_tokens_mo",
        title="Which tokens repeat inside each window?",
        difficulty="hard",
        summary="Mo's algorithm: answer offline range queries by reordering them so a sliding window moves O((n + q)·sqrt n) steps in total.",
        params=["tokens", "queries"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["mo's algorithm", "offline queries", "sqrt decomposition", "sliding window"],
    )
