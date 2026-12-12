def solve(addresses: list[int], size: int) -> int:
    banks = {}
    for a in addresses:
        for w in range(a // 4, (a + size - 1) // 4 + 1):
            banks.setdefault(w % 32, set()).add(w)
    return max((len(s) for s in banks.values()), default=0)
