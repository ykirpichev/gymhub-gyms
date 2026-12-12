import math


def solve(scores: list[float], labels: list[int]) -> list[float]:
    n = len(scores)
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    rank = [0] * n
    for pos, i in enumerate(order):
        rank[i] = pos + 1

    def gain(l):
        return 2 ** l - 1

    def disc(r):
        return 1.0 / math.log2(1 + r)

    ideal = sorted(labels, reverse=True)
    idcg = sum(gain(l) * disc(r + 1) for r, l in enumerate(ideal))
    lam = [0.0] * n
    if idcg == 0:
        return lam
    for i in range(n):
        for j in range(n):
            if labels[i] > labels[j]:
                delta = abs(gain(labels[i]) - gain(labels[j])) * abs(disc(rank[i]) - disc(rank[j])) / idcg
                rho = 1.0 / (1.0 + math.exp(scores[i] - scores[j]))
                lam[i] += delta * rho
                lam[j] -= delta * rho
    return lam
