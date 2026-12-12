def solve(
    x: list[float],
    g: list[float],
    h: list[float],
    lam: float,
    gamma: float,
) -> list[float | None]:
    order = sorted(range(len(x)), key=lambda i: x[i])
    G, H = sum(g), sum(h)
    parent = G * G / (H + lam)
    gl = hl = 0.0
    best = [None, 0.0]
    for pos in range(len(order) - 1):
        i, j = order[pos], order[pos + 1]
        gl += g[i]
        hl += h[i]
        if x[j] == x[i]:
            continue
        gr, hr = G - gl, H - hl
        gain = 0.5 * (gl * gl / (hl + lam) + gr * gr / (hr + lam) - parent) - gamma
        if gain > best[1]:
            best = [(x[i] + x[j]) / 2, gain]
    return best
