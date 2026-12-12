from typing import Literal


def solve(layout: Literal["plain", "pad", "xor"], coords: list[list[int]]) -> int:
    banks = {}
    for r, c in coords:
        if layout == "plain":
            w = 32 * r + c
        elif layout == "pad":
            w = 33 * r + c
        else:
            w = 32 * r + (c ^ (r % 32))
        banks.setdefault(w % 32, set()).add(w)
    return max((len(s) for s in banks.values()), default=0)
