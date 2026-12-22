import random
import signal
from collections import defaultdict

from gymkit.spec import Problem


def reference(train, labels, folds, new, m):
    category = defaultdict(lambda: [0, 0])               # category -> [sum, count]
    fold = defaultdict(lambda: [0, 0])
    both = defaultdict(lambda: [0, 0])
    for c, y, f in zip(train, labels, folds):
        for cell in (category[c], fold[f], both[f, c]):
            cell[0] += y
            cell[1] += 1
    all_sum, all_count = sum(labels), len(labels)

    def encode(total, count, prior):
        return (total + m * prior) / (count + m) if count else prior

    out = []
    for c, f in zip(train, folds):
        prior = (all_sum - fold[f][0]) / (all_count - fold[f][1])
        out.append(encode(category[c][0] - both[f, c][0], category[c][1] - both[f, c][1], prior))
    overall = all_sum / all_count
    return [out, [encode(*category.get(c, (0, 0)), overall) for c in new]]


def _limited(fn, seconds=10):
    """Fail a case that runs far longer than the intended algorithm needs."""
    def stop(*_):
        raise TimeoutError(f"still running after {seconds} s: look for a better algorithm")
    try:
        old = signal.signal(signal.SIGALRM, stop)
    except (ValueError, AttributeError):  # not the main thread, or no SIGALRM
        return fn()
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def case(name, seed, n, categories, folds, m, new=20):
    rng = random.Random(seed)
    rate = [rng.random() for _ in range(categories)]
    ids = [min(int(rng.expovariate(4 / categories)), categories - 1) for _ in range(n)]
    return {"_name": name, "train": [f"m{i}" for i in ids], "labels": [int(rng.random() < rate[i]) for i in ids],
            "folds": [rng.randrange(folds) for _ in range(n)],
            "new": [f"m{rng.randrange(categories + categories // 5 + 1)}" for _ in range(new)], "m": m}


def cases():
    return [
        {"_name": "two folds by hand", "train": ["a", "a", "b", "a", "b", "c"], "labels": [1, 0, 1, 1, 0, 1],
         "folds": [0, 0, 0, 1, 1, 1], "new": ["a", "c", "z"], "m": 2.0},
        {"_name": "no smoothing", "train": ["a", "b", "a", "c"], "labels": [1, 0, 0, 1], "folds": [0, 1, 1, 0],
         "new": ["b", "z"], "m": 0},
        {"_name": "folds of different size", "train": ["x"] * 5 + ["y"], "labels": [1, 1, 1, 1, 0, 0],
         "folds": [3, 3, 3, 3, 9, 9], "new": ["y"], "m": 1.0},
        case("300 rows", 1, 300, 40, 5, 10.0),
        case("200,000 rows, 50 folds", 2, 200_000, 50_000, 50, 20.0, new=5000),
    ]


def call(module, args):
    return _limited(lambda: module.solve(*args))


def build():
    return Problem(slug="out_of_fold_encoding", title="Encode merchants without leaking", difficulty="medium",
                   summary="Smoothed out-of-fold target encoding in one pass.", params=["train", "labels", "folds", "new", "m"],
                   reference=reference, functional_cases=cases, call=call)
