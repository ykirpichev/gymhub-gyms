def solve(alpha, cost_ratio, max_gamma):
    best_g, best_s = 0, 1.0
    for g in range(1, max_gamma + 1):
        e = g + 1 if alpha == 1 else (1 - alpha ** (g + 1)) / (1 - alpha)
        s = e / (g * cost_ratio + 1)
        if s > best_s + 1e-12:
            best_g, best_s = g, s
    return [best_g, best_s]
