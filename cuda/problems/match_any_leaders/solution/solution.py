def solve(keys: list[int]) -> list[list[int]]:
    masks = []
    for k in keys:
        m = 0
        for j, other in enumerate(keys):
            if other == k:
                m |= 1 << j
        masks.append(m)
    leaders = [(m & -m).bit_length() - 1 for m in masks]
    adds = [bin(m).count("1") if leaders[i] == i else 0 for i, m in enumerate(masks)]
    return [masks, leaders, adds]
