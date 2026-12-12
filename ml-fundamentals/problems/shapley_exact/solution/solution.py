import itertools
import math


def solve(n: int, v: dict[str, float]) -> list[float]:
    def key(s):
        return ",".join(str(i) for i in sorted(s))

    phi = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        total = 0.0
        for size in range(n):
            weight = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
            for s in itertools.combinations(others, size):
                total += weight * (v[key(s + (i,))] - v[key(s)])
        phi.append(total)
    return phi
