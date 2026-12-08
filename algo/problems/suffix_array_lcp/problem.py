import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1000, "cpp": 70, "rust": 70}


def reference(text):
    n = len(text)
    rank = [ord(c) for c in text]
    sa = list(range(n))
    M = max(n, 256) + 2
    k = 1
    while True:
        keys = [rank[i] * M + (rank[i + k] + 1 if i + k < n else 0) for i in range(n)]
        sa.sort(key=keys.__getitem__)
        new_rank = [0] * n
        r = 0
        for idx in range(1, n):
            if keys[sa[idx]] != keys[sa[idx - 1]]:
                r += 1
            new_rank[sa[idx]] = r
        rank = new_rank
        if r == n - 1 or k >= n:
            break
        k *= 2
    lcp = [0] * n
    h = 0
    for i in range(n):
        p = rank[i]
        if p == 0:
            h = 0
            continue
        j = sa[p - 1]
        while i + h < n and j + h < n and text[i + h] == text[j + h]:
            h += 1
        lcp[p] = h
        if h:
            h -= 1
    return {"sa": sa, "lcp": lcp}


def _random(seed, n, alphabet, name):
    rng = random.Random(seed)
    return {"_name": name, "text": "".join(rng.choice(alphabet) for _ in range(n))}


def _periodic(seed, n, period, noise, name):
    rng = random.Random(seed)
    base = "".join(rng.choice("abc") for _ in range(period))
    chars = list((base * (n // period + 1))[:n])
    for _ in range(noise):
        chars[rng.randrange(n)] = rng.choice("abcd")
    return {"_name": name, "text": "".join(chars)}


def functional_cases():
    return [
        {"_name": "example", "text": "abracadabra"},
        {"_name": "one letter", "text": "z"},
        {"_name": "two letters", "text": "ba"},
        {"_name": "one letter repeated", "text": "aaaaaaa"},
        {"_name": "all different", "text": "dcbaefg"},
        {"_name": "periodic", "text": "abcabcabcab"},
        {"_name": "mississippi", "text": "mississippi"},
        _random(1, 30, "ab", "random binary n=30"),
        _random(2, 500, "abc", "random n=500"),
        {"_name": "one letter repeated n=3000", "text": "q" * 3000},
        _periodic(3, 5000, 7, 5, "periodic with noise n=5000"),
    ]


def performance_case(seed: int = 0):
    return _periodic(seed, 50_000, 40, 20, "perf")


def build() -> Problem:
    return Problem(
        slug="suffix_array_lcp",
        title="Suffix array and LCP of a token log",
        difficulty="hard",
        summary="Sort all suffixes by prefix doubling in O(n log² n), then Kasai's algorithm gives every adjacent longest common prefix in O(n).",
        params=["text"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["strings", "suffix array", "LCP"],
    )
