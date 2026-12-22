import signal

import numpy as np

from gymkit.spec import Problem


def reference(X, g, h, lam, gamma, min_child):
    G, H = sum(g), sum(h)
    parent = G * G / (H + lam)
    best = None
    for j in range(len(X[0])):
        rows = sorted((i for i in range(len(X)) if X[i][j] is not None), key=lambda i: X[i][j])
        missing = [i for i in range(len(X)) if X[i][j] is None]
        gm, hm = sum(g[i] for i in missing), sum(h[i] for i in missing)
        gl = hl = 0.0
        for a, b in zip(rows, rows[1:]):
            gl += g[a]
            hl += h[a]
            if X[a][j] == X[b][j]:
                continue
            for left in (False, True):
                GL, HL = (gl + gm, hl + hm) if left else (gl, hl)
                GR, HR = G - GL, H - HL
                if HL < min_child or HR < min_child:
                    continue
                gain = 0.5 * (GL * GL / (HL + lam) + GR * GR / (HR + lam) - parent) - gamma
                if gain > (best[3] if best else 1e-9):
                    best = [j, (X[a][j] + X[b][j]) / 2, left, gain]
    return best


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


def check(got, want, case):
    if want is None or got is None:
        assert got is want, f"got {got}, expected {want}"
        return
    assert isinstance(got, (list, tuple)) and len(got) == 4, "return [feature, threshold, missing_left, gain] or None"
    j, threshold, missing_left, gain = got
    X, g, h, lam = case["X"], case["g"], case["h"], case["lam"]
    assert j in range(len(X[0])), f"there is no feature {j}"
    left = [bool(missing_left) if row[j] is None else row[j] < threshold for row in X]
    GL, HL = sum(v for v, s in zip(g, left) if s), sum(v for v, s in zip(h, left) if s)
    G, H = sum(g), sum(h)
    assert min(HL, H - HL) >= case["min_child"] - 1e-9, "a child is below min_child"
    real = 0.5 * (GL**2 / (HL + lam) + (G - GL) ** 2 / (H - HL + lam) - G**2 / (H + lam)) - case["gamma"]
    assert abs(real - gain) <= 1e-6 * max(1, abs(real)), f"that split has gain {real:.6g}, not {gain:.6g}"
    assert real >= want[3] - 1e-6 * max(1, abs(want[3])), f"gain {real:.6g} is not the best, {want[3]:.6g}: {want[:3]}"
    values = sorted({row[j] for row in X if row[j] is not None})
    assert any(abs((a + b) / 2 - threshold) <= 1e-9 * max(1, abs(threshold)) for a, b in zip(values, values[1:])), \
        "the threshold is not halfway between two consecutive values"


def case(name, seed, n, d, holes, lam=1.0, gamma=0.0, min_child=1.0, digits=1, signal_=2.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).round(digits)
    gone = rng.random((n, d)) < holes
    z = signal_ * (np.where(gone[:, d - 1], 1.0, np.where(X[:, d - 1] > 0.3, 1.0, -1.0)))
    y = rng.random(n) < 1 / (1 + np.exp(-z))
    p = np.clip(rng.normal(0.5, 0.1, n), 0.05, 0.95).round(3)
    return {"_name": name, "X": [[None if m else float(v) for v, m in zip(r, k)] for r, k in zip(X, gone)],
            "g": (p - y).round(4).tolist(), "h": (p * (1 - p)).round(4).tolist(), "lam": lam, "gamma": gamma, "min_child": min_child}


def cases():
    return [
        {"_name": "the missing rows belong on the left", "X": [[1.0], [2.0], [8.0], [9.0], [None], [None]],
         "g": [-0.5, -0.5, 0.5, 0.5, -0.5, -0.5], "h": [0.25] * 6, "lam": 1.0, "gamma": 0.0, "min_child": 0.1},
        {"_name": "a feature that is always missing", "X": [[None, 1.0], [None, 2.0], [None, 3.0]], "g": [-1.0, 0.5, 1.0],
         "h": [1.0, 1.0, 1.0], "lam": 0.5, "gamma": 0.0, "min_child": 0.5},
        {"_name": "the best split has a child that is too small", "X": [[1.0], [2.0], [3.0], [4.0], [5.0]],
         "g": [-3.0, 0.5, 0.6, 0.4, 0.7], "h": [0.2, 1.0, 1.0, 1.0, 1.0], "lam": 1.0, "gamma": 0.0, "min_child": 1.0},
        {"_name": "missing rows make a child large enough", "X": [[1.0], [2.0], [3.0], [4.0], [None], [None]],
         "g": [-2.0, 0.6, 0.5, 0.7, -0.9, -0.8], "h": [0.5, 1.0, 1.0, 1.0, 1.0, 1.0], "lam": 1.0, "gamma": 0.0, "min_child": 1.5},
        {"_name": "gamma removes every split", "X": [[1.0], [2.0], [3.0]], "g": [-0.1, 0.1, 0.1], "h": [1.0] * 3,
         "lam": 1.0, "gamma": 2.0, "min_child": 0.0},
        case("200 rows, repeated values", 1, 200, 3, 0.2, min_child=5.0),
        case("no holes", 2, 150, 4, 0.0, lam=5.0, gamma=0.5),
        case("20,000 rows, five features", 3, 20_000, 5, 0.3, digits=3, min_child=10.0),
    ]


def call(module, args):
    return _limited(lambda: module.solve(*args))


def build():
    return Problem(slug="split_with_missing", title="Split a table with holes", difficulty="hard",
                   summary="Sparsity-aware split search over several features.",
                   params=["X", "g", "h", "lam", "gamma", "min_child"], reference=reference, functional_cases=cases,
                   compare=check, call=call)
