import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 16, "rust": 16}


def reference(s):
    # one pass over the separated string "#a#b#...#": radii there cover both parities
    t = "#" + "#".join(s) + "#"
    m = len(t)
    p = [0] * m
    c = r = 0
    for i in range(m):
        if i < r:
            p[i] = min(r - i, p[2 * c - i])
        while i - p[i] - 1 >= 0 and i + p[i] + 1 < m and t[i - p[i] - 1] == t[i + p[i] + 1]:
            p[i] += 1
        if i + p[i] > r:
            c, r = i, i + p[i]
    count = sum((v + 1) // 2 for v in p)
    best_len, best_start = 0, 0
    for i, v in enumerate(p):
        start = (i - v) // 2
        if v > best_len or (v == best_len and start < best_start):
            best_len, best_start = v, start
    return [count, best_start, best_len]


def _random(seed, n, alphabet, name):
    rng = random.Random(seed)
    return {"_name": name, "s": "".join(rng.choice(alphabet) for _ in range(n))}


def functional_cases():
    return [
        {"_name": "example", "s": "abacabba"},
        {"_name": "one letter", "s": "x"},
        {"_name": "all the same", "s": "aaaaaaa"},
        {"_name": "no long palindrome", "s": "abcdefg"},
        {"_name": "even longest", "s": "xyzzyw"},
        {"_name": "tie goes left", "s": "abacdcd"},
        _random(1, 50, "ab", "random two letters"),
        {"_name": "long run", "s": "b" + "a" * 5000 + "c"},
        _random(2, 20000, "abc", "random n=20000"),
    ]


def performance_case(seed: int = 0):
    rng = random.Random(seed)
    parts = []
    while sum(map(len, parts)) < 300000:
        half = "".join(rng.choice("acgt") for _ in range(rng.randint(1, 3000)))
        parts.append(half + half[::-1][rng.randint(0, 1):])
    return {"_name": "perf", "s": "".join(parts)[:300000]}


def build() -> Problem:
    return Problem(
        slug="palindrome_spans",
        title="Mirror-image spans in a genome read",
        difficulty="hard",
        summary="Manacher's algorithm: every palindrome centre's radius in O(n), giving the count of palindromic substrings and the longest one.",
        params=["s"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["strings", "palindromes", "manacher"],
    )
