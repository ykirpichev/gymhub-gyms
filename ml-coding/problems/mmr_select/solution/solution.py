def solve(rel: list[float], sim: list[list[float]], k: int, lam: float) -> list[int]:
    selected: list[int] = []
    rest = list(range(len(rel)))
    while len(selected) < k:
        def value(i: int) -> float:
            penalty = max((sim[i][j] for j in selected), default=0.0)
            return lam * rel[i] - (1 - lam) * penalty
        best = max(rest, key=lambda i: (value(i), -i))
        selected.append(best)
        rest.remove(best)
    return selected
