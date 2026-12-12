def solve(
    shape: list[int],
    stride: list[int],
    tile: list[int],
    coord: list[int],
) -> list[int | list[int]]:
    (M, N), (sm, sn), (tm, tn), (a, b) = shape, stride, tile, coord
    row0, col0 = a * tm, b * tn
    rows = max(0, min(tm, M - row0))
    cols = max(0, min(tn, N - col0))
    return [row0 * sm + col0 * sn, [rows, cols], [sm, sn]]
