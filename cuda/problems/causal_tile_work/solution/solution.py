def solve(T: int, bq: int, bk: int) -> list[float]:
    visited = diagonal = computed = 0
    for q0 in range(0, T, bq):
        q1 = min(q0 + bq, T) - 1
        for k0 in range(0, T, bk):
            if k0 > q1:
                break
            k1 = min(k0 + bk, T) - 1
            visited += 1
            if k1 > q0:
                diagonal += 1
            computed += (q1 - q0 + 1) * (k1 - k0 + 1)
    return [visited, diagonal, (T * (T + 1) / 2) / computed]
