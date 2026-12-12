def solve(keys: list[int], k: int, bits: int, digit_bits: int) -> list[int | list[int]]:
    mask = (1 << digit_bits) - 1
    cand = list(keys)
    sizes = []
    for shift in range(bits - digit_bits, -1, -digit_bits):
        counts = [0] * (1 << digit_bits)
        for x in cand:
            counts[(x >> shift) & mask] += 1
        d = mask
        while counts[d] < k:
            k -= counts[d]
            d -= 1
        cand = [x for x in cand if (x >> shift) & mask == d]
        sizes.append(len(cand))
    return [cand[0], sizes]
