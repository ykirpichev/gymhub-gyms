import random
from functools import lru_cache

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1000, "cpp": 5, "rust": 5}


def reference(text, vocab):
    pieces = sorted(set(vocab))
    n = len(text)

    @lru_cache(maxsize=None)
    def split(i):
        if i == n:
            return [[]]
        out = []
        for p in pieces:
            if text.startswith(p, i):
                for rest in split(i + len(p)):
                    out.append([p] + rest)
        return out

    return sorted(" ".join(parts) for parts in split(0))


def _random(seed, name):
    rng = random.Random(seed)
    letters = "ab"
    vocab = sorted({"".join(rng.choice(letters) for _ in range(rng.randint(1, 3))) for _ in range(5)})
    text = "".join(rng.choice(vocab) for _ in range(rng.randint(3, 6)))
    return {"_name": name, "text": text, "vocab": vocab}


def functional_cases():
    return [
        {"_name": "example", "text": "unbreakable", "vocab": ["un", "break", "able", "unb", "reak", "a", "ble", "breakable"]},
        {"_name": "no split", "text": "abc", "vocab": ["ab", "bc", "a"]},
        {"_name": "one piece", "text": "token", "vocab": ["token", "tok"]},
        {"_name": "duplicates in the vocabulary", "text": "aa", "vocab": ["a", "a", "aa"]},
        {"_name": "dead end at the last letter", "text": "aaaaaaaaab", "vocab": ["a", "aa", "aaa"]},
        {"_name": "overlapping pieces", "text": "catsanddog", "vocab": ["cat", "cats", "and", "sand", "dog"]},
        _random(1, "random 1"),
        _random(2, "random 2"),
        {"_name": "many splits", "text": "abababab", "vocab": ["a", "b", "ab", "ba", "aba", "bab"]},
    ]


def performance_case(seed: int = 0):
    rng = random.Random(seed)
    head = "a" * 58
    tail = rng.choice(["bd", "db", "dd"])          # no piece contains "d": a dead end after 58 letters
    return {"_name": "perf", "text": head + tail, "vocab": ["a", "aa", "aaa", "aaaa", "b", "c"]}


def build() -> Problem:
    return Problem(
        slug="token_splits",
        title="Every way to split a word into tokens",
        difficulty="medium",
        summary="List every segmentation of a string into vocabulary tokens, with memoized backtracking so dead-end suffixes are explored once.",
        params=["text", "vocab"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["backtracking", "memoization"],
    )
