def solve(sizes: list[int]) -> list[int]:
    n = len(sizes)
    best = None
    for k in range(1, n + 1):
        segments = [sizes[s:s + k] for s in range(0, n, k)]
        peak = sum(seg[-1] for seg in segments) + max(sum(seg) for seg in segments)
        if best is None or peak < best[1]:
            best = [k, peak]
    if best is None:
        raise ValueError("Provide at least one layer")
    return best
