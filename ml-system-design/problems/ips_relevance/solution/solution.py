def solve(logs: list[list[int]], propensity: list[float], n_items: int, clip: float) -> list[float]:
    total = [0.0] * n_items
    count = [0] * n_items
    for item, pos, clicked in logs:
        total[item] += clicked / max(propensity[pos], clip)
        count[item] += 1
    return [total[i] / count[i] if count[i] else 0.0 for i in range(n_items)]
