import math


def solve(problems: list[list[int]], k: int) -> float:
    total = 0.0
    for n, c in problems:
        total += 1.0 - math.comb(n - c, k) / math.comb(n, k)
    return total / len(problems)
