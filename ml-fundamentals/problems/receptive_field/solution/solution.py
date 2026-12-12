def solve(layers: list[list[int]]) -> list[int]:
    r, j = 1, 1
    for k, s, d in layers:
        r += (k - 1) * d * j
        j *= s
    return [r, j]
