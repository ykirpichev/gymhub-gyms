import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 4000, "cpp": 35, "rust": 35}


def reference(last):
    # independent check: rebuild the first column by stable sort, then follow first -> last pairs
    n = len(last)
    order = sorted(range(n), key=lambda i: last[i])   # order[j]: position in `last` of the j-th row's first char
    out = []
    row = order[0]                                       # the "$" in the last column ...
    for _ in range(n - 1):
        row = order[row]
        out.append(last[row])
    return "".join(out)


def _bwt(text):
    s = text + "$"
    n = len(s)
    # prefix doubling suffix array (rotation order equals suffix order with a unique smallest sentinel)
    rank = [ord(c) for c in s]
    sa = list(range(n))
    k = 1
    while True:
        key = [(rank[i], rank[i + k] if i + k < n else -1) for i in range(n)]
        sa.sort(key=key.__getitem__)
        new = [0] * n
        for a, b in zip(sa, sa[1:]):
            new[b] = new[a] + (key[a] != key[b])
        rank = new
        if rank[sa[-1]] == n - 1:
            break
        k *= 2
    return "".join(s[i - 1] for i in sa)


def _text(seed, n, alphabet):
    rng = random.Random(seed)
    return "".join(rng.choice(alphabet) for _ in range(n))


def _case(text, name):
    return {"_name": name, "last": _bwt(text)}


def functional_cases():
    return [
        _case("banana", "example"),
        _case("x", "one character"),
        _case("zzzzzzzzzz", "one repeated character"),
        _case("the_quick-brown,fox.jumps", "mostly distinct"),
        _case("abracadabra_abracadabra", "repeats"),
        _case(_text(1, 50, "ab"), "two letters"),
        _case(_text(2, 20000, "acgt"), "dna-like n=20000"),
        _case(_text(3, 5000, "abcdefghijklmnopqrstuvwxyz0123456789_.,-"), "wide alphabet"),
    ]


def performance_case(seed: int = 0):
    return _case(_text(seed, 300000, "abcdefgh_"), "perf")


def build() -> Problem:
    return Problem(
        slug="inverse_bwt",
        title="Unpack a Burrows-Wheeler shard",
        difficulty="hard",
        summary="Invert the Burrows-Wheeler transform in O(n) with the last-to-first mapping.",
        params=["last"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["strings", "burrows-wheeler", "compression", "lf mapping"],
    )
