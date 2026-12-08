import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 5000, "cpp": 35, "rust": 35}


def reference(text, queries):
    # exact: doubling, then binary search, with direct slice comparison (C-speed) on the remaining gap
    n = len(text)
    out = []
    for a, b in queries:
        if a == b:
            out.append(n - a)
            continue
        limit = n - max(a, b)
        step, lo = 1, 0
        while lo + step <= limit and text[a + lo:a + lo + step] == text[b + lo:b + lo + step]:
            lo += step
            step *= 2
        while step:
            if lo + step <= limit and text[a + lo:a + lo + step] == text[b + lo:b + lo + step]:
                lo += step
            step //= 2
        out.append(lo)
    return out


def _case(seed, text, q, name):
    rng = random.Random(seed)
    n = len(text)
    return {"_name": name, "text": text, "queries": [[rng.randrange(n), rng.randrange(n)] for _ in range(q)]}


def _nearly_periodic(seed, n, period):
    rng = random.Random(seed)
    unit = "".join(rng.choice("abc") for _ in range(period))
    chars = list((unit * (n // period + 1))[:n])
    for _ in range(n // 5000):
        chars[rng.randrange(n)] = rng.choice("abc")
    return "".join(chars)


def functional_cases():
    rng = random.Random(3)
    return [
        {"_name": "example", "text": "abcabcabd", "queries": [[0, 3], [1, 4], [0, 6], [2, 2], [8, 5]]},
        {"_name": "one letter", "text": "z", "queries": [[0, 0]]},
        {"_name": "repeated letter", "text": "a" * 3000, "queries": [[0, 1], [5, 2999], [100, 7], [0, 0]]},
        {"_name": "no common prefix", "text": "abcdef", "queries": [[0, 1], [2, 5], [5, 0]]},
        _case(4, "xyz" * 1000, 300, "periodic"),
        _case(5, "".join(rng.choice("ab") for _ in range(2000)), 2000, "random two letters"),
        _case(6, _nearly_periodic(6, 20000, 37), 5000, "nearly periodic n=20000"),
    ]


def performance_case(seed: int = 0):
    # half the queries start a whole number of periods apart, so their answers run long
    rng = random.Random(seed)
    n, period = 200000, 997
    text = _nearly_periodic(seed, n, period)
    queries = []
    for k in range(50000):
        a = rng.randrange(n)
        b = (a + period * rng.randint(1, 50)) % n if k % 2 else rng.randrange(n)
        queries.append([a, b])
    return {"_name": "perf", "text": text, "queries": queries}


def build() -> Problem:
    return Problem(
        slug="substring_lcp",
        title="Where two spans of a corpus stop agreeing",
        difficulty="hard",
        summary="Polynomial rolling hashes: compare any two substrings in O(1), then binary-search the longest common prefix of two suffixes.",
        params=["text", "queries"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["strings", "hashing", "rolling hash", "binary search"],
    )
