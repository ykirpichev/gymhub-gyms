def solve(values: list[int], keep: list[int]) -> list[int | list[int]]:
    mask = 0
    for i, k in enumerate(keep):
        if k:
            mask |= 1 << i
    slots = []
    out = [None] * bin(mask).count("1")
    for i, v in enumerate(values):
        if keep[i]:
            slot = bin(mask & ((1 << i) - 1)).count("1")
            slots.append(slot)
            out[slot] = v
        else:
            slots.append(-1)
    return [mask, slots, out]
