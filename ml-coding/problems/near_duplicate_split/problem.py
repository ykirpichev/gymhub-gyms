"""Grader for near_duplicate_split. Private: learners see PROBLEM.md, HINTS.md and the starter only."""

import math
import random
import signal

from gymkit.spec import Problem

LIMIT_S = 10


def reference(docs, threshold, test_fraction):
    sets = []
    for text in docs:
        w = text.lower().split()
        sets.append({tuple(w[i:i + 3]) for i in range(max(1, len(w) - 2))})
    holders = {}
    links = [[] for _ in docs]
    for i, s in enumerate(sets):
        near = set()
        for item in s:
            bucket = holders.setdefault(item, [])
            near.update(bucket)
            bucket.append(i)
        for j in near:
            if len(s & sets[j]) / len(s | sets[j]) >= threshold:
                links[i].append(j)
                links[j].append(i)
    groups = [-1] * len(docs)
    for i in range(len(docs)):
        if groups[i] < 0:
            groups[i], stack = i, [i]
            while stack:
                for j in links[stack.pop()]:
                    if groups[j] < 0:
                        groups[j] = i
                        stack.append(j)
    size = [groups.count(r) if groups[r] == r and links[r] else 1 for r in range(len(docs))]
    room, chosen = math.floor(test_fraction * len(docs)), set()
    for r in sorted((i for i in range(len(docs)) if groups[i] == i), key=lambda i: (-size[i], i)):
        if size[r] <= room:
            room -= size[r]
            chosen.add(r)
    return groups, [i for i, g in enumerate(groups) if g in chosen]


class _Slow(Exception):
    pass


def call(module, args):
    def stop(_signum, _frame):
        raise _Slow

    before = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, LIMIT_S)
    try:
        return module.solve(*args)
    except _Slow:
        raise AssertionError(f"still running after {LIMIT_S} s: only compare documents that share a shingle") from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def compare(got, want, case):
    if not isinstance(got, (tuple, list)) or len(got) != 2:
        raise AssertionError("return (groups, test)")
    for name, a, b in zip(("groups", "test"), got, want):
        a = list(a)
        if a == b:
            continue
        if len(a) != len(b):
            raise AssertionError(f"{name}: got {len(a)} entries, expected {len(b)}\n  got: {str(a)[:200]}\n  expected: {str(b)[:200]}")
        at = next(i for i, (p, q) in enumerate(zip(a, b)) if p != q)
        raise AssertionError(f"{name}[{at}]: got {a[at]!r}, expected {b[at]!r}")


def _corpus(seed, n, length, copies, words=4000, edits=2):
    rng = random.Random(seed)
    docs = []
    while len(docs) < n:
        if docs and rng.random() < copies:
            w = rng.choice(docs[-200:]).split()
            for _ in range(rng.randint(0, edits)):
                w[rng.randrange(len(w))] = f"w{rng.randrange(words)}"
        else:
            w = [f"w{rng.randrange(words)}" for _ in range(rng.randint(length - 5, length + 5))]
        docs.append(" ".join(w))
    return docs


def functional_cases():
    base = "a b c d e f g h i j".split()
    chain = [" ".join(base[i:i + 7]) for i in range(4)]
    cases = [
        ("example", ["the cat sat on the mat today", "the cat sat on the mat", "Buy now", "buy  now", "one two three four"], 0.8, 0.5),
        ("no documents", [], 0.5, 0.2),
        ("empty and short documents", ["", "  ", "hi", "Hi", "hi there", "hi there you"], 0.5, 0.4),
        ("links chain through the middle", chain, 0.6, 1.0),
        ("a similarity equal to the threshold links", ["a b c d", "b c d e", "x y z"], 1 / 3, 0.7),
        ("repeated phrases count once", ["go go go go go go", "go go go", "go go go stop"], 0.6, 0.5),
        ("skip a group that does not fit, keep looking", ["p q r s"] * 4 + ["k l m n"] * 3 + ["u v w x"] * 2 + ["z"], 0.9, 0.35),
        ("a later document joins two groups", ["a b c d e", "d e f g h", "a b c d e f g h"], 0.5, 0.5),
        ("threshold 1: same shingles only", ["a b c a b c", "b c a b c a", "a b c a b c a"], 1.0, 0.5),
        ("random, many copies", _corpus(1, 300, 20, 0.5), 0.55, 0.2),
        ("random, small vocabulary", _corpus(2, 200, 9, 0.2, words=4), 0.3, 0.3),
        ("12,000 documents", _corpus(3, 12_000, 30, 0.2, words=30_000), 0.6, 0.1),
    ]
    return [{"_name": n, "docs": d, "threshold": t, "test_fraction": f} for n, d, t, f in cases]


def build() -> Problem:
    return Problem(
        slug="near_duplicate_split", title="Keep near-duplicates out of the test set", difficulty="hard",
        summary="Group near-duplicate documents by shingle overlap and split without separating a group.",
        params=["docs", "threshold", "test_fraction"],
        reference=reference, functional_cases=functional_cases, call=call, compare=compare,
    )
