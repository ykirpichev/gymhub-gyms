def solve(keys: list[int], shift: int, bits: int) -> list[list[int]]:
    mask = (1 << bits) - 1
    counts = [0] * (1 << bits)
    for k in keys:
        counts[(k >> shift) & mask] += 1
    offsets, total = [], 0
    for c in counts:
        offsets.append(total)
        total += c
    cursor = list(offsets)
    out = [0] * len(keys)
    for k in keys:
        d = (k >> shift) & mask
        out[cursor[d]] = k
        cursor[d] += 1
    return [counts, offsets, out]
