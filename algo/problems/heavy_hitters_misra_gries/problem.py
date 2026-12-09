import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1000, "cpp": 35, "rust": 35}


def reference(tokens, k):
    # the same summary with a global offset: stored value - offset = counter; a decrement-all is offset += 1,
    # and buckets by stored value find the counters that reach zero
    stored, buckets, offset = {}, {}, 0
    for t in tokens:
        if t in stored:
            v = stored[t]
            buckets[v].discard(t)
            stored[t] = v + 1
            buckets.setdefault(v + 1, set()).add(t)
        elif len(stored) < k:
            stored[t] = offset + 1
            buckets.setdefault(offset + 1, set()).add(t)
        else:
            offset += 1
            for gone in buckets.pop(offset, ()):
                del stored[gone]
    return sorted([t, v - offset] for t, v in stored.items())


def _zipf(seed, n, vocab, k, name):
    rng = random.Random(seed)
    weights = [1 / (i + 1) for i in range(vocab)]
    ids = list(range(vocab))
    rng.shuffle(ids)
    return {"_name": name, "tokens": rng.choices(ids, weights=weights, k=n), "k": k}


def functional_cases():
    return [
        {"_name": "example", "tokens": [5, 1, 5, 2, 5, 3, 1, 5], "k": 2},
        {"_name": "k = 1: majority vote", "tokens": [2, 2, 1, 1, 1, 2, 2], "k": 1},
        {"_name": "one token", "tokens": [9] * 20, "k": 3},
        {"_name": "all distinct", "tokens": list(range(30)), "k": 4},
        {"_name": "k above the distinct count: exact", "tokens": [3, 1, 3, 2, 1, 3], "k": 10},
        {"_name": "empty", "tokens": [], "k": 2},
        _zipf(1, 2000, 300, 5, "zipf 2000, k = 5"),
        _zipf(2, 20000, 5000, 50, "zipf 20000, k = 50"),
    ]


def performance_case(seed: int = 0):
    return _zipf(seed, 300000, 100000, 100, "perf")


def build() -> Problem:
    return Problem(
        slug="heavy_hitters_misra_gries",
        title="The most frequent tokens in one pass",
        difficulty="medium",
        summary="The Misra-Gries summary: k counters find every token that occurs more than n/(k+1) times in a stream, deterministically.",
        params=["tokens", "k"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["heavy hitters", "streaming", "sketch", "hash map"],
    )
