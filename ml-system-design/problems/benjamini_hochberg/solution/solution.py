def solve(pvalues: list[float], alpha: float) -> list[int]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: (pvalues[i], i))
    k = 0
    for rank, i in enumerate(order, start=1):
        if pvalues[i] <= rank * alpha / m:
            k = rank
    return sorted(order[:k])
