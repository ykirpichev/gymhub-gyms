import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2500, "cpp": 25, "rust": 25}

MASK = (1 << 64) - 1


def _mix(x):
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def reference(docs, b, r, min_agree):
    # signatures built salt by salt; candidates by sorting (band key, doc) per band
    k = b * r
    hashed = [sorted({_mix(t) for t in doc}) for doc in docs]
    sig = [[0] * k for _ in docs]
    for i in range(k):
        salt = _mix(i)
        for d, hs in enumerate(hashed):
            sig[d][i] = min(h ^ salt for h in hs)
    cand = set()
    for band in range(b):
        keyed = sorted((tuple(s[band * r:(band + 1) * r]), d) for d, s in enumerate(sig))
        start = 0
        for end in range(1, len(keyed) + 1):
            if end == len(keyed) or keyed[end][0] != keyed[start][0]:
                group = [d for _, d in keyed[start:end]]
                for x in range(len(group)):
                    for y in range(x + 1, len(group)):
                        cand.add((group[x], group[y]))
                start = end
    return [[a, c] for a, c in sorted(cand) if sum(1 for i in range(k) if sig[a][i] == sig[c][i]) >= min_agree]


def _corpus(seed, n, length, families, b, r, min_agree, name):
    rng = random.Random(seed)
    docs = [[rng.randrange(2**62) for _ in range(length)] for _ in range(n - families * 2)]
    for _ in range(families):
        base = [rng.randrange(2**62) for _ in range(length)]
        docs.append(list(base))
        twin = list(base)
        for _ in range(rng.randint(0, length // 4)):
            twin[rng.randrange(length)] = rng.randrange(2**62)
        docs.append(twin)
    rng.shuffle(docs)
    return {"_name": name, "docs": docs, "b": b, "r": r, "min_agree": min_agree}


def functional_cases():
    ex = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7], [10, 11, 12], [10, 11, 12, 13], [20, 21, 22, 23, 24]]
    return [
        {"_name": "example", "docs": ex, "b": 4, "r": 2, "min_agree": 4},
        {"_name": "identical documents", "docs": [[5, 6, 7], [7, 6, 5], [5, 5, 6, 7]], "b": 2, "r": 3, "min_agree": 6},
        {"_name": "disjoint documents", "docs": [[1, 2], [3, 4], [5, 6]], "b": 4, "r": 2, "min_agree": 1},
        {"_name": "one document", "docs": [[1, 2, 3]], "b": 2, "r": 2, "min_agree": 0},
        {"_name": "b = 1", "docs": ex, "b": 1, "r": 8, "min_agree": 0},
        {"_name": "r = 1, min_agree = 0", "docs": ex, "b": 16, "r": 1, "min_agree": 0},
        _corpus(1, 200, 20, 30, 8, 4, 16, "200 documents"),
        _corpus(2, 1000, 30, 100, 16, 2, 20, "1000 documents"),
    ]


def performance_case(seed: int = 0):
    return _corpus(seed, 3000, 40, 300, 8, 4, 16, "perf")


def build() -> Problem:
    return Problem(
        slug="minhash_near_duplicates",
        title="Near-duplicate documents in a training corpus",
        difficulty="hard",
        summary="MinHash signatures estimate Jaccard similarity; locality-sensitive hashing by bands finds the similar pairs without comparing all of them.",
        params=["docs", "b", "r", "min_agree"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["minhash", "locality-sensitive hashing", "jaccard", "deduplication"],
    )
