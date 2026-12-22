import signal

import numpy as np

from gymkit.spec import Problem


def reference(points, eps, min_points):
    P = np.asarray(points, dtype=np.int64).reshape(-1, 2)
    near = [np.flatnonzero(((P - p) ** 2).sum(axis=1) <= eps * eps) for p in P]
    core = np.array([len(n) >= min_points for n in near], dtype=bool)
    labels = np.full(len(P), -1)
    clusters = 0
    for i in np.flatnonzero(core):
        if labels[i] >= 0:
            continue
        labels[i] = clusters
        stack = [i]
        while stack:
            reached = near[stack.pop()]
            new = reached[core[reached] & (labels[reached] < 0)]
            labels[new] = clusters
            stack.extend(new)
        clusters += 1
    out = labels.copy()
    for i in np.flatnonzero(~core):
        cores = near[i][core[near[i]]]
        if len(cores):
            out[i] = labels[cores].min()
    return out.tolist()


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


def case(name, seed, sizes, noise, eps, min_points, spread, span):
    rng = np.random.default_rng(seed)
    parts = [rng.normal(rng.uniform(0, span, 2), spread, (n, 2)) for n in sizes]
    t = rng.uniform(0, np.pi, 80 if noise else 0)      # an arc: not a round cluster
    parts.append(np.column_stack([np.cos(t), np.sin(t)]) * span / 3 + span * 1.5)
    parts.append(rng.uniform(0, span, (noise, 2)))
    P = np.concatenate(parts).round().astype(int)
    return {"_name": name, "points": P[rng.permutation(len(P))].tolist(), "eps": eps, "min_points": min_points}


def cases():
    return [
        {"_name": "exactly eps apart", "points": [[0, 0], [3, 4], [6, 8], [20, 0], [100, 100]], "eps": 5, "min_points": 2},
        {"_name": "a border point between two clusters",
         "points": [[10, 0], [20, 0], [21, 0], [22, 0], [20, 5], [0, 0], [-1, 0], [-2, 0], [0, 5]], "eps": 10, "min_points": 5},
        {"_name": "duplicates make a core point", "points": [[1, 1], [1, 1], [1, 1], [9, 9]], "eps": 1, "min_points": 3},
        {"_name": "no points", "points": [], "eps": 1, "min_points": 1},
        case("three blobs, an arc and noise", 1, [40, 60, 30], 25, 50, 5, 20, 1000),
        case("5,000 stops", 2, [900, 1500, 700, 1200], 620, 60, 12, 150, 8000),
    ]


def call(module, args):
    return _limited(lambda: module.solve(*args))


def build():
    return Problem(slug="dbscan_labels", title="Find delivery hotspots", difficulty="medium",
                   summary="DBSCAN with exact rules for borders and cluster numbers.",
                   params=["points", "eps", "min_points"], reference=reference, functional_cases=cases, call=call)
