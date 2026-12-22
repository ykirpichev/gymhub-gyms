import signal

import numpy as np

from gymkit.spec import Problem


def reference(samples, votes, y, classes):
    y = np.asarray(y)
    n = len(y)
    counts = np.zeros((n, classes), dtype=int)
    out = []
    for drawn, vote in zip(samples, votes):
        free = np.ones(n, dtype=bool)
        free[drawn] = False
        rows = np.flatnonzero(free)
        counts[rows, np.asarray(vote)[rows]] += 1
        seen = counts.sum(axis=1) > 0
        wrong = counts.argmax(axis=1) != y
        out.append(float(wrong[seen].mean()) if seen.any() else None)
    return out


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


def case(name, seed, trees, n, classes, accuracy):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, classes, n)
    samples = rng.integers(0, n, (trees, n))
    votes = np.where(rng.random((trees, n)) < accuracy, y, rng.integers(0, classes, (trees, n)))
    for t in range(trees):
        votes[t, samples[t]] = y[samples[t]]          # a deep tree is always right on its own rows
    return {"_name": name, "samples": samples.tolist(), "votes": votes.tolist(), "y": y.tolist(), "classes": classes}


def cases():
    return [
        {"_name": "three trees, four rows", "samples": [[0, 0, 1, 2], [3, 3, 1, 1], [0, 2, 3, 3]],
         "votes": [[0, 1, 1, 0], [1, 1, 1, 0], [0, 0, 1, 0]], "y": [0, 1, 1, 0], "classes": 2},
        {"_name": "the first tree drew every row", "samples": [[1, 0], [1, 1]], "votes": [[0, 1], [1, 1]],
         "y": [0, 1], "classes": 2},
        case("30 trees, three classes", 1, 30, 40, 3, 0.4),
        case("400 trees, 5,000 rows", 2, 400, 5000, 4, 0.35),
    ]


def call(module, args):
    return _limited(lambda: module.solve(*args))


def build():
    return Problem(slug="oob_error", title="Score a forest out of bag", difficulty="medium",
                   summary="The out-of-bag error curve with incremental vote counts.",
                   params=["samples", "votes", "y", "classes"], reference=reference, functional_cases=cases, call=call)
