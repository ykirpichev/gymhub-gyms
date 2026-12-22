def solve(X, g, h, lam, gamma, min_child):
    G, H = sum(g), sum(h)
    parent = G * G / (H + lam)
    best = None
    for j in range(len(X[0])):
        rows = sorted((i for i in range(len(X)) if X[i][j] is not None), key=lambda i: X[i][j])
        missing = [i for i in range(len(X)) if X[i][j] is None]
        gm, hm = sum(g[i] for i in missing), sum(h[i] for i in missing)
        gl = hl = 0.0
        for a, b in zip(rows, rows[1:]):
            gl += g[a]
            hl += h[a]
            if X[a][j] == X[b][j]:
                continue
            for left in (False, True):
                GL, HL = (gl + gm, hl + hm) if left else (gl, hl)
                GR, HR = G - GL, H - HL
                if HL < min_child or HR < min_child:
                    continue
                gain = 0.5 * (GL * GL / (HL + lam) + GR * GR / (HR + lam) - parent) - gamma
                if gain > (best[3] if best else 1e-9):
                    best = [j, (X[a][j] + X[b][j]) / 2, left, gain]
    return best
