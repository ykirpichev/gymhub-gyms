MASK = (1 << 64) - 1


def mix64(x: int) -> int:
    """splitmix64's finaliser: a fixed 64-bit hash of a non-negative integer."""
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def solve(docs: list[list[int]], b: int, r: int, min_agree: int) -> list[list[int]]:
    pass
