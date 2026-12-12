def solve(data: list[list[float]]) -> list[list[list[float]]]:
    P = len(data)
    v = [list(row) for row in data]
    for s in range(P - 1):
        msgs = [((g + 1) % P, (g - s) % P, v[g][(g - s) % P]) for g in range(P)]
        for dst, chunk, value in msgs:
            v[dst][chunk] += value
    middle = [list(row) for row in v]
    for s in range(P - 1):
        msgs = [((g + 1) % P, (g + 1 - s) % P, v[g][(g + 1 - s) % P]) for g in range(P)]
        for dst, chunk, value in msgs:
            v[dst][chunk] = value
    return [middle, v]
