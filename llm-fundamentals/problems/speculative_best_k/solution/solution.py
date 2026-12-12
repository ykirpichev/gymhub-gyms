def solve(alpha: float, c: float, k_max: int) -> list[float]:
    best = None
    for k in range(1, k_max + 1):
        speed = (1 - alpha ** (k + 1)) / (1 - alpha) / (k * c + 1)
        if best is None or speed > best[1]:
            best = [k, speed]
    return best
