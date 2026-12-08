import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1200, "cpp": 45, "rust": 45}


def _suffix_array(text):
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
    return sa, lcp


def reference(text):
    n = len(text)
    sa, lcp = _suffix_array(text)
    distinct = n * (n + 1) // 2 - sum(lcp)
    best = max(lcp)
    repeat = ""
    if best:
        i = lcp.index(best)
        repeat = text[sa[i]:sa[i] + best]
    return {"distinct": distinct, "longest_repeat": repeat}


def _random(seed, n, alphabet, name):
    rng = random.Random(seed)
    return {"_name": name, "text": "".join(rng.choice(alphabet) for _ in range(n))}


def _with_passages(seed, n, name):
    # Random text with several long passages pasted in more than once (boilerplate).
    rng = random.Random(seed)
    chars = [rng.choice("abcdefghij") for _ in range(n)]
    for _ in range(12):
        length = rng.randint(50, 400)
        src = rng.randrange(n - length)
        dst = rng.randrange(n - length)
        chars[dst:dst + length] = chars[src:src + length]
    return {"_name": name, "text": "".join(chars)}


def functional_cases():
    return [
        {"_name": "example", "text": "abcabcx"},
        {"_name": "overlapping repeat", "text": "aaaa"},
        {"_name": "one letter", "text": "q"},
        {"_name": "no repeats", "text": "abcdef"},
        {"_name": "tie: smallest wins", "text": "xyzxyzabcqabcq"},
        {"_name": "two equal letters", "text": "bb"},
        {"_name": "banana", "text": "banana"},
        _random(1, 25, "ab", "random binary n=25"),
        _random(2, 400, "abc", "random n=400"),
        _with_passages(3, 5000, "pasted passages n=5000"),
    ]


def performance_case(seed: int = 0):
    return _with_passages(seed, 50_000, "perf")


def build() -> Problem:
    return Problem(
        slug="corpus_repeats",
        title="Distinct and repeated substrings of a corpus shard",
        difficulty="hard",
        summary="With a suffix array and LCP array: distinct substrings are n(n+1)/2 minus the LCP sum, and the longest repeat is the largest LCP.",
        params=["text"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["strings", "suffix array", "LCP"],
    )
