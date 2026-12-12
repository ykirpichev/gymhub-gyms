import math


def solve(
    latencies: list[float | int | None],
    ps: list[float],
    deadline_ms: float,
) -> list[float | list[float | int | None]]:
    answered = sorted(x for x in latencies if x is not None)
    if answered:
        n = len(answered)
        percentiles = [answered[max(1, math.ceil(p * n / 100)) - 1] for p in ps]
    else:
        percentiles = [None for _ in ps]
    good = sum(1 for x in answered if x <= deadline_ms)
    return [percentiles, good / len(latencies) if latencies else 0.0]
