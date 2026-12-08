import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1000, "cpp": 8, "rust": 8}


def reference(s):
    # z-function check: p is a period of s[:i] iff z[p] >= i - p; the shortest period only grows with i
    n = len(s)
    z = [0] * n
    l = r = 0
    for i in range(1, n):
        if i < r:
            z[i] = min(r - i, z[i - l])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]:
            z[i] += 1
        if i + z[i] > r:
            l, r = i, i + z[i]
    out, p = [], 1
    for i in range(1, n + 1):
        while p < i and z[p] < i - p:
            p += 1
        out.append(p)
    return out


def _fib_word(n):
    a, b = "a", "ab"
    while len(b) < n:
        a, b = b, b + a
    return b[:n]


def _random(seed, n, alphabet, name):
    rng = random.Random(seed)
    return {"_name": name, "s": "".join(rng.choice(alphabet) for _ in range(n))}


def functional_cases():
    return [
        {"_name": "example", "s": "abaabab"},
        {"_name": "one character", "s": "q"},
        {"_name": "all the same", "s": "zzzzzz"},
        {"_name": "no repetition", "s": "abcdefgh"},
        {"_name": "exact repeats", "s": "okokokokok"},
        {"_name": "broken near the end", "s": "abcabcabcabcabd"},
        {"_name": "partial unit", "s": "abcab"},
        _random(1, 40, "ab", "random two letters"),
        {"_name": "fibonacci word", "s": _fib_word(5000)},
        _random(2, 20000, "abc", "random n=20000"),
    ]


def performance_case(seed: int = 0):
    return {"_name": "perf", "s": _fib_word(300000)}


def build() -> Problem:
    return Problem(
        slug="shortest_period",
        title="The repeating unit of a heartbeat log",
        difficulty="medium",
        summary="The prefix function (KMP failure links): the shortest period of every prefix in O(n) total.",
        params=["s"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["strings", "prefix function", "kmp", "periods"],
    )
