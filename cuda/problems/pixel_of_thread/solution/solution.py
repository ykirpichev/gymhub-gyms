def solve(
    width: int,
    height: int,
    bx: int,
    by: int,
    block_x: int,
    block_y: int,
    thread_x: int,
    thread_y: int,
) -> int:
    col = block_x * bx + thread_x
    row = block_y * by + thread_y
    if row >= height or col >= width:
        return -1
    return row * width + col
