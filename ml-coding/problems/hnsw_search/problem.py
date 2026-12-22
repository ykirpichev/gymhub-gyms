"""Grader for hnsw_search. Private: learners see PROBLEM.md, HINTS.md and the starter only.

Cases hold `distances` (one per item); the grader wraps them in a counting `dist`.
"""

import numpy as np

from gymkit.spec import Problem


def _run(solve, distances, layers, entry, deleted, ef, k):
    calls = {}

    def dist(i):
        if isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < len(distances):
            raise AssertionError(f"dist({i!r}): not an item id")
        calls[int(i)] = calls.get(int(i), 0) + 1
        return distances[i]

    graphs = [{int(a): list(b) for a, b in layer.items()} for layer in layers]
    return {"ids": solve(dist, graphs, entry, set(deleted), ef, k), "calls": calls}


def _reference(dist, layers, entry, deleted, ef, k):
    known = {}

    def key(i):
        if i not in known:
            known[i] = (dist(i), i)
        return known[i]

    here = entry
    for graph in layers[:-1]:
        moved = True
        while moved:
            best = min((key(n) for n in graph[here]), default=(float("inf"), 0))
            moved = best < key(here)
            here = best[1] if moved else here
    met, expanded = {here}, set()
    frontier, live = [key(here)], [key(here)] if here not in deleted else []
    while True:
        rest = sorted(f for f in frontier if f[1] not in expanded)
        if not rest or (len(live) == ef and rest[0] > live[-1]):
            return [i for _, i in live[:k]]
        expanded.add(rest[0][1])
        for n in layers[-1][rest[0][1]]:
            if n in met:
                continue
            met.add(n)
            if len(live) < ef or key(n) < live[-1]:
                frontier.append(key(n))
                if n not in deleted:
                    live = sorted([*live, key(n)])[:ef]


def reference(*args):
    return _run(_reference, *args)


def call(module, args):
    return _run(module.solve, *args)


def compare(got, want, case):
    if list(got["ids"]) != want["ids"]:
        raise AssertionError(f"ids: got {list(got['ids'])}, expected {want['ids']}")
    twice = [i for i, n in got["calls"].items() if n > 1]
    if twice:
        raise AssertionError(f"dist was called more than once for {len(twice)} items, for example item {twice[0]}")
    if len(got["calls"]) > len(want["calls"]):
        extra = sorted(set(got["calls"]) - set(want["calls"]))[:5]
        raise AssertionError(f"dist was called for {len(got['calls'])} items, the search needs {len(want['calls'])}; "
                             f"not needed, for example: {extra}")


def _index(name, seed, n, degree, ef, k, dead=0.0, layers=3, dim=8, decimals=None):
    """Layers of a k-nearest-neighbour graph, links in both directions."""
    rng = np.random.default_rng(seed)
    points, query = rng.normal(size=(n, dim)), rng.normal(size=dim)
    graphs, members = [], np.arange(n)
    for _ in range(layers):
        m = len(members)
        near = np.argsort(((points[members][:, None] - points[members][None]) ** 2).sum(-1), axis=1)[:, 1:degree + 1] if m <= 600 else None
        if near is None:
            square = (points[members] ** 2).sum(1)
            near = np.argpartition(square[:, None] + square - 2 * points[members] @ points[members].T, degree, axis=1)[:, :degree + 1]
        links = {int(i): set() for i in members}
        for a, row in zip(members, near):
            for b in members[row]:
                if a != b:
                    links[int(a)].add(int(b))
                    links[int(b)].add(int(a))
        graphs.insert(0, {str(a): sorted(b) for a, b in links.items()})
        members = np.sort(rng.choice(members, max(1, m // 12), replace=False))
    top = min(int(i) for i in graphs[0])
    d = np.sqrt(((points - query) ** 2).sum(1))
    if decimals is not None:
        d = d.round(decimals)
    gone = np.flatnonzero(rng.random(n) < dead).tolist()
    return {"_name": name, "distances": d.tolist(), "layers": graphs, "entry": top, "deleted": gone, "ef": ef, "k": k}


def _small(name, distances, layers, entry, deleted, ef, k):
    layers = [{str(a): b for a, b in layer.items()} for layer in layers]
    return {"_name": name, "distances": distances, "layers": layers, "entry": entry, "deleted": deleted, "ef": ef, "k": k}


def functional_cases():
    line = {0: [1], 1: [0, 2], 2: [1, 3], 3: [2, 4], 4: [3]}
    return [
        _small("example", [3.2, 2.2, 1.2, 0.2, 0.8], [{0: [4], 4: [0]}, line], 0, [3], 2, 2),
        _small("one item", [1.0], [{0: []}], 0, [], 3, 2),
        _small("the only item is deleted", [1.0], [{0: []}], 0, [0], 3, 2),
        _small("fewer results than k", [1.0, 2.0, 0.5], [{0: [1], 1: [0], 2: []}], 0, [], 5, 3),
        _small("ef = 1 stops at a local optimum", [3.0, 2.0, 5.0, 1.0], [{0: [1], 1: [0, 2], 2: [1, 3], 3: [2]}], 0, [], 1, 1),
        _small("ef = 3 gets past it", [3.0, 2.0, 5.0, 1.0], [{0: [1], 1: [0, 2], 2: [1, 3], 3: [2]}], 0, [], 3, 1),
        _small("equal distances: the lower id first", [1.0, 1.0, 1.0, 1.0], [{3: [2, 0], 2: [3, 1], 0: [3, 1], 1: [0, 2]}], 3, [], 2, 2),
        _small("everything near is deleted", [2.0, 1.0, 0.1, 0.2, 3.0], [{0: [1], 1: [0, 2], 2: [1, 3], 3: [2, 4], 4: [3]}], 0, [1, 2, 3], 2, 2),
        _index("300 items", 1, 300, 5, 12, 5),
        _index("300 items, 40% deleted", 2, 300, 5, 12, 5, dead=0.4),
        _index("rounded distances, many ties", 3, 300, 6, 10, 10, decimals=1),
        _index("one layer", 4, 200, 4, 8, 3, layers=1),
        _index("5,000 items", 5, 5000, 10, 40, 10, dead=0.1),
    ]


def build() -> Problem:
    return Problem(
        slug="hnsw_search", title="Search an HNSW graph", difficulty="hard",
        summary="Walk a layered proximity graph with a beam, counting distance computations and skipping deleted items.",
        params=["distances", "layers", "entry", "deleted", "ef", "k"],
        reference=reference, functional_cases=functional_cases, call=call, compare=compare,
    )
