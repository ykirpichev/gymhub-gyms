def solve(p: list[float], q: float) -> list[int]:
    m = len(p)
    order = sorted(range(m), key=lambda i: (p[i], i))
    k = 0
    for rank, i in enumerate(order, start=1):
        if p[i] <= rank * q / m:
            k = rank
    return sorted(order[:k])
