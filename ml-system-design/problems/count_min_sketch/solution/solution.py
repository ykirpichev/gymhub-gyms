def solve(width: int, params: list[list[int]], stream: list[int], queries: list[int]) -> list[int]:
    p = 2147483647
    table = [[0] * width for _ in params]

    def col(r, x):
        a, b = params[r]
        return ((a * x + b) % p) % width

    for x in stream:
        for r in range(len(params)):
            table[r][col(r, x)] += 1
    return [min(table[r][col(r, q)] for r in range(len(params))) for q in queries]
