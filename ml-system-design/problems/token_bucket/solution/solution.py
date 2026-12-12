def solve(rate: float, capacity: float, requests: list[list[float]]) -> list[bool]:
    tokens = float(capacity)
    last = 0.0
    out = []
    for t, cost in requests:
        tokens = min(capacity, tokens + (t - last) * rate)
        last = t
        if tokens + 1e-9 >= cost:
            tokens -= cost
            out.append(True)
        else:
            out.append(False)
    return out
