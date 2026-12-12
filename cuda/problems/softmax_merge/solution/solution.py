import math


def merge(x, y):
    m = max(x[0], y[0])
    fx, fy = math.exp(x[0] - m), math.exp(y[0] - m)
    return [m, x[1] * fx + y[1] * fy, x[2] * fx + y[2] * fy]


def solve(scores: list[float], values: list[float], chunk: int) -> list[float]:
    total = None
    for start in range(0, len(scores), chunk):
        state = None
        for s, v in zip(scores[start:start + chunk], values[start:start + chunk]):
            element = [s, 1.0, v]
            state = element if state is None else merge(state, element)
        total = state if total is None else merge(total, state)
    return total
