def solve(conf, small_ok, large_ok, thresholds, small_cost, large_cost, target):
    n = len(conf)
    best = None
    for t in thresholds:
        esc = [c < t for c in conf]
        acc = sum(large_ok[i] if esc[i] else small_ok[i] for i in range(n)) / n
        cost = small_cost + large_cost * sum(esc) / n
        if acc + 1e-12 < target:
            continue
        key = (cost, -acc, t)
        if best is None or key < best[0]:
            best = (key, [t, acc, cost])
    return None if best is None else best[1]
