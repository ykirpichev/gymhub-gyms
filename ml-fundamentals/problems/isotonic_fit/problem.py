import signal

import numpy as np

from gymkit.spec import Problem


def reference(scores, labels, live):
    knots, index = np.unique(np.asarray(scores, float), return_inverse=True)
    weight = np.bincount(index).tolist()
    total = np.bincount(index, weights=labels).tolist()
    stack = []
    for s, w in zip(total, weight):
        size = 1
        while stack and stack[-1][0] * w >= s * stack[-1][1]:
            s0, w0, size0 = stack.pop()
            s, w, size = s + s0, w + w0, size + size0
        stack.append((s, w, size))
    fitted = np.repeat([s / w for s, w, _ in stack], [size for _, _, size in stack])
    return np.interp(live, knots, fitted).tolist()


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


def case(name, seed, n, digits, live=20, falling=False):
    rng = np.random.default_rng(seed)
    scores = rng.beta(2, 2, n).round(digits)
    rate = 1 - scores if falling else 1 / (1 + np.exp(-12 * (scores - 0.6)))
    return {"_name": name, "scores": scores.tolist(), "labels": (rng.random(n) < rate).astype(int).tolist(),
            "live": rng.uniform(-0.1, 1.1, live).round(4).tolist()}


def cases():
    return [
        {"_name": "one violation", "scores": [0.1, 0.2, 0.3, 0.4], "labels": [0, 1, 0, 1], "live": [0.1, 0.25, 0.35, 0.9, 0.0]},
        {"_name": "equal scores are merged first", "scores": [0.5, 0.5, 0.5, 0.2, 0.8], "labels": [1, 0, 0, 0, 1],
         "live": [0.5, 0.35, 0.65]},
        {"_name": "a merge that reaches far back", "scores": [1, 2, 3, 4, 5, 6], "labels": [0, 1, 1, 1, 0, 0],
         "live": [1.5, 2, 3, 6]},
        {"_name": "a single score", "scores": [0.7, 0.7], "labels": [1, 0], "live": [0.1, 0.7, 0.9]},
        case("300 rows with ties", 1, 300, 2),
        case("the score ranks backwards", 2, 200, 3, falling=True),
        case("200,000 rows", 3, 200_000, 7, live=2000),
        case("200,000 rows, ranked backwards", 4, 200_000, 7, live=200, falling=True),
    ]


def call(module, args):
    return _limited(lambda: module.solve(*args))


def build():
    return Problem(slug="isotonic_fit", title="Calibrate a boosted model", difficulty="hard",
                   summary="Isotonic calibration with pool adjacent violators in linear time.",
                   params=["scores", "labels", "live"], reference=reference, functional_cases=cases, call=call)
