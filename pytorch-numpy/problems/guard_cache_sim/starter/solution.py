Call = list[list[int] | str]  # [shape, dtype]
CacheEntry = list[str | list[int]]  # [dtype, pattern]


def solve(calls: list[Call], limit: int) -> list[int | list[CacheEntry]]:
    """Return [number of compiles, number of eager calls, cache entries as [dtype, pattern]]."""
    raise NotImplementedError
