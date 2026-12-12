def solve(row: int, col: int) -> list[int | list[int]]:
    def one(r, c):
        lane = (r % 8) * 4 + c // 2
        i = (2 if r >= 8 else 0) + c % 2
        return [lane, i]

    if col >= 0:
        return one(row, col)
    return sorted(one(row, c) for c in range(8))
