import math


def solve(conf: list[float], correct: list[int], bins: int) -> float:
    groups = {}
    for c, ok in zip(conf, correct):
        b = min(int(math.floor(c * bins)), bins - 1)
        groups.setdefault(b, []).append((c, ok))
    n = len(conf)
    ece = 0.0
    for items in groups.values():
        acc = sum(ok for _, ok in items) / len(items)
        avg = sum(c for c, _ in items) / len(items)
        ece += len(items) / n * abs(acc - avg)
    return ece
