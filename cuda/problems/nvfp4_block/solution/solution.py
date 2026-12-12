from typing import Literal


def solve(block: list[float], scheme: Literal["nvfp4", "mxfp4"]) -> list[float | list[float]]:
    grid = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    amax = max((abs(x) for x in block), default=0)
    if amax == 0:
        scale = 1.0
    elif scheme == "nvfp4":
        scale = amax / 6
    else:
        p = 1.0
        while p * 2 <= amax:
            p *= 2
        while p > amax:
            p /= 2
        scale = p / 4
    out = []
    for x in block:
        m = min(abs(x) / scale, 6)
        best = 0
        for i in range(1, 8):
            d, db = abs(grid[i] - m), abs(grid[best] - m)
            if d < db or (d == db and i % 2 == 0):
                best = i
        out.append((-1 if x < 0 else 1) * grid[best] * scale)
    return [scale, out]
