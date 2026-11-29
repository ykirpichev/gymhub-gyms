import math


def solve(problems, k):
    total = 0.0
    for n, c in problems:
        total += 1.0 - math.comb(n - c, k) / math.comb(n, k)
    return total / len(problems)
