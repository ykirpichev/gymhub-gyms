def solve(addresses: list[int], line: int, sets: int, ways: int) -> list[int]:
    cache = [[] for _ in range(sets)]
    hits = misses = 0
    for a in addresses:
        ln = a // line
        s = cache[ln % sets]
        if ln in s:
            hits += 1
            s.remove(ln)
        else:
            misses += 1
            if len(s) == ways:
                s.pop(0)
        s.append(ln)
    return [hits, misses]
