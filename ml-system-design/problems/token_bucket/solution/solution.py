def solve(rate, capacity, requests):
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
