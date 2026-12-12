def solve(tiles: int, iters: int, blocks: int) -> list[list[list[int]]]:
    total = tiles * iters
    out = []
    for g in range(blocks):
        x, end = g * total // blocks, (g + 1) * total // blocks
        segments = []
        while x < end:
            tile = x // iters
            stop = min(end, (tile + 1) * iters)
            segments.append([tile, x - tile * iters, stop - tile * iters])
            x = stop
        out.append(segments)
    return out
