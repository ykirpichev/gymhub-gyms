Call = list[list[int] | str]  # [shape, dtype]
CacheEntry = list[str | list[int]]  # [dtype, pattern]


def solve(calls: list[Call], limit: int) -> list[int | list[CacheEntry]]:
    first = {}
    dynamic: dict[int, set[int]] = {}
    entries: list[CacheEntry] = []
    compiles = eager = 0
    for shape, dtype in calls:
        assert isinstance(shape, list) and isinstance(dtype, str)
        rank = len(shape)
        if rank not in first:
            first[rank] = list(shape)
            dynamic[rank] = set()
        else:
            for d, (a, b) in enumerate(zip(first[rank], shape)):
                if a != b:
                    dynamic[rank].add(d)
        hit = any(
            e_dtype == dtype and isinstance(pattern, list)
            and len(pattern) == rank and all(p == -1 or p == s for p, s in zip(pattern, shape))
            for e_dtype, pattern in entries
        )
        if hit:
            continue
        if len(entries) >= limit:
            eager += 1
            continue
        entries.append([dtype, [-1 if d in dynamic[rank] else s for d, s in enumerate(shape)]])
        compiles += 1
    return [compiles, eager, entries]
