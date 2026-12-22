"""Grader for gbdt_fit_predict. Private: learners see PROBLEM.md, HINTS.md and the starter only."""

import signal

import numpy as np

from gymkit.runner import default_compare
from gymkit.spec import Problem

LIMIT_S = 10


def reference(X, y, X_test, rounds, depth, lr, lam, min_child, bins):
    """Level by level with one 2-D histogram per feature, independent of the published solution."""
    x, t = np.asarray(X, float), np.asarray(y, float)
    q = np.asarray(X_test, float).reshape(-1, x.shape[1])
    n, width = x.shape
    edges = [np.unique(np.quantile(x[:, j], np.arange(1, bins) / bins)) for j in range(width)]
    codes = [np.searchsorted(edges[j], x[:, j]) for j in range(width)]
    qcodes = [np.searchsorted(edges[j], q[:, j]) for j in range(width)]
    F = np.full(n, np.log(t.sum() / (n - t.sum())))
    FQ = np.full(len(q), F[0])
    losses = [float(np.mean(np.logaddexp(0, F) - t * F))]
    for _ in range(rounds):
        p = np.exp(-np.logaddexp(0, -F))
        g, h = p - t, p * (1 - p)
        node, qnode = np.zeros(n, int), np.zeros(len(q), int)
        nodes, frontier = 1, [0]
        for _level in range(depth):
            G, H = np.bincount(node, g, nodes), np.bincount(node, h, nodes)
            C = np.bincount(node, minlength=nodes)
            table = []
            for j in range(width):
                size = len(edges[j]) + 1
                flat = node * size + codes[j]
                gl, hl, cl = (np.bincount(flat, w, nodes * size).reshape(nodes, size).cumsum(1)[:, :-1]
                              for w in (g, h, np.ones(n)))
                gr, hr = G[:, None] - gl, H[:, None] - hl
                gain = (gl * gl / (hl + lam) + gr * gr / (hr + lam) - (G * G / (H + lam))[:, None]) / 2
                bad = (cl < 0.5) | (cl > C[:, None] - 0.5) | (hl < min_child) | (hr < min_child)
                gain[bad] = -np.inf
                table.append(gain)
            following = []
            old, qold = node.copy(), qnode.copy()
            for v in frontier:
                top = max(gain[v].max() for gain in table)
                if top <= 1e-9:
                    continue
                j, e = next((j, int(np.argmax(gain[v] >= top - 1e-9))) for j, gain in enumerate(table)
                            if gain[v].max() >= top - 1e-9)
                node[(old == v) & (codes[j] > e)] = nodes
                qnode[(qold == v) & (qcodes[j] > e)] = nodes
                following += [v, nodes]
                nodes += 1
            frontier = following
            if not frontier:
                break
        value = -np.bincount(node, g, nodes) / (np.bincount(node, h, nodes) + lam)
        F, FQ = F + lr * value[node], FQ + lr * value[qnode]
        losses.append(float(np.mean(np.logaddexp(0, F) - t * F)))
    return losses, np.exp(-np.logaddexp(0, -FQ)).tolist()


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
        raise AssertionError(f"still running after {LIMIT_S} s: build histograms instead of testing thresholds one by one") from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def compare(got, want, case):
    if not isinstance(got, (tuple, list)) or len(got) != 2:
        raise AssertionError("return (train_loss, test_prob)")
    default_compare(got[0], want[0], 1e-7, 1e-6, "train_loss")
    default_compare(got[1], want[1], 1e-7, 1e-6, "test_prob")


def _case(name, X, y, X_test, rounds=3, depth=2, lr=0.3, lam=1.0, min_child=0.0, bins=16):
    return {"_name": name, "X": X, "y": y, "X_test": X_test, "rounds": rounds, "depth": depth, "lr": lr,
            "lam": lam, "min_child": min_child, "bins": bins}


def _random(name, seed, n, d, m, decimals=None, **kw):
    rng = np.random.default_rng(seed)
    x, q = rng.normal(size=(n, d)), rng.normal(size=(m, d))
    if decimals is not None:
        x, q = x.round(decimals), q.round(decimals)
    z = 2 * x[:, 0] * (x[:, 1 % d] > 0) - x[:, -1] + 0.3
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    y[0], y[1] = 0, 1
    return _case(name, x.tolist(), y.tolist(), q.tolist(), **kw)


def functional_cases():
    line = [[1.0], [2.0], [3.0], [4.0]]
    xor = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]]
    return [
        _case("example", line, [0, 0, 1, 1], [[0.0], [9.0]], rounds=1, depth=1, lr=1.0, bins=4),
        _case("no rounds: the prior", line, [0, 1, 1, 1], [[2.0]], rounds=0),
        _case("depth 0: one leaf per tree", line, [0, 1, 1, 1], [[2.0]], rounds=3, depth=0),
        _case("constant feature", [[5.0], [5.0], [5.0]], [0, 1, 1], [[5.0], [6.0]]),
        _case("equal features: the lower index wins", [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], [0, 0, 1, 1],
              [[1.0, 4.0], [4.0, 1.0]], rounds=2, depth=1),
        _case("a value on the edge goes left", [[1.0], [2.0], [2.0], [2.0], [3.0]], [0, 0, 0, 1, 1],
              [[2.0], [2.0000001]], rounds=2, depth=1, bins=2),
        _case("two levels for an interaction", xor, [0, 1, 1, 0, 0], xor, rounds=4, depth=2, bins=8),
        _case("min_child blocks small leaves", line + [[5.0], [6.0]], [1, 0, 0, 0, 0, 1], line, depth=3, min_child=0.4),
        _random("ties on rounded data", 3, 80, 3, 20, decimals=0, rounds=6, depth=3, bins=8),
        _random("random 400 x 5", 4, 400, 5, 50, rounds=12, depth=4, lr=0.2, lam=0.5, min_child=1.0, bins=32),
        _random("strong shrinkage, large lam", 5, 200, 4, 30, rounds=8, depth=3, lr=0.05, lam=20.0, bins=10),
        _random("60,000 rows", 6, 60_000, 8, 200, rounds=12, depth=5, lr=0.3, lam=1.0, min_child=1.0, bins=64),
    ]


def build() -> Problem:
    return Problem(
        slug="gbdt_fit_predict", title="Train a histogram-boosted tree model", difficulty="hard",
        summary="Fit binned second-order boosted trees for binary classification and score new rows.",
        params=["X", "y", "X_test", "rounds", "depth", "lr", "lam", "min_child", "bins"],
        reference=reference, functional_cases=functional_cases, call=call, compare=compare,
    )
