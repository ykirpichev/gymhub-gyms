def solve(lane: int) -> list[list[list[int]]]:
    group, t = lane // 4, lane % 4
    a = [[group + (8 if i in (2, 3, 6, 7) else 0), 2 * t + (i & 1) + (8 if i >= 4 else 0)] for i in range(8)]
    b = [[2 * t + (i & 1) + (8 if i >= 2 else 0), group] for i in range(4)]
    c = [[group + (8 if i >= 2 else 0), 2 * t + (i & 1)] for i in range(4)]
    return [a, b, c]
