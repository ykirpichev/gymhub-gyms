def solve(ratio: list[float], adv: list[float], eps: float) -> float:
    total = 0.0
    for r, a in zip(ratio, adv):
        clipped = min(max(r, 1 - eps), 1 + eps)
        total += min(r * a, clipped * a)
    return total / len(ratio)
