import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1000, "cpp": 12, "rust": 12}


def reference(prompt, log):
    # per position: doubling then binary search with direct slice comparison
    m, n = len(prompt), len(log)
    out = []
    for j in range(n):
        limit = min(m, n - j)
        lo, step = 0, 1
        while lo + step <= limit and log[j + lo:j + lo + step] == prompt[lo:lo + step]:
            lo += step
            step *= 2
        while step:
            if lo + step <= limit and log[j + lo:j + lo + step] == prompt[lo:lo + step]:
                lo += step
            step //= 2
        out.append(lo)
    return out


def _brute(prompt, log):
    out = []
    for j in range(len(log)):
        k = 0
        while k < len(prompt) and j + k < len(log) and log[j + k] == prompt[k]:
            k += 1
        out.append(k)
    return out


def _random(seed, m, n, alphabet, name):
    rng = random.Random(seed)
    return {"_name": name, "prompt": "".join(rng.choice(alphabet) for _ in range(m)),
            "log": "".join(rng.choice(alphabet) for _ in range(n))}


def _near_copies(seed, m, n):
    rng = random.Random(seed)
    prompt = "".join(rng.choice("ab_") for _ in range(m))
    log = []
    while len(log) < n:
        cut = rng.randint(1, m)
        log.extend(prompt[:cut])
        if rng.random() < 0.5:
            log.append(rng.choice("ab_"))
    return {"_name": "perf", "prompt": prompt, "log": "".join(log[:n])}


def functional_cases():
    return [
        {"_name": "example", "prompt": "tool_call", "log": "atool_tootool_call"},
        {"_name": "no match", "prompt": "secret", "log": "public_output"},
        {"_name": "empty log", "prompt": "abc", "log": ""},
        {"_name": "prompt longer than log", "prompt": "abcdefgh", "log": "abc"},
        {"_name": "back to back", "prompt": "ab1", "log": "ab1ab1ab1"},
        {"_name": "overlapping", "prompt": "aab", "log": "aaaabaab"},
        {"_name": "one letter", "prompt": "aaaa", "log": "aaaaaaa"},
        _random(1, 4, 60, "ab", "random small"),
        _random(2, 300, 50000, "ab", "random n=50000"),
    ]


def performance_case(seed: int = 0):
    return _near_copies(seed, 1000, 300000)


def build() -> Problem:
    return Problem(
        slug="prefix_matches",
        title="How much of the system prompt leaked here?",
        difficulty="medium",
        summary="The Z-function: for every position of a text, the longest prefix of a pattern that starts there, in linear time.",
        params=["prompt", "log"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["strings", "z-function", "pattern matching"],
    )
