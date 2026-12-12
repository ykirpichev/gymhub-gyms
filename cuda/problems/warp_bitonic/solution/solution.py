def solve(lanes: list[float]) -> list[list[float]]:
    v = list(lanes)
    n = len(v)
    steps = []
    k = 2
    while k <= n:
        j = k // 2
        while j > 0:
            new = []
            for i in range(n):
                p = v[i ^ j]
                lower = (i & j) == 0
                ascending = (i & k) == 0
                new.append(min(v[i], p) if lower == ascending else max(v[i], p))
            v = new
            steps.append(list(v))
            j //= 2
        k *= 2
    return steps
