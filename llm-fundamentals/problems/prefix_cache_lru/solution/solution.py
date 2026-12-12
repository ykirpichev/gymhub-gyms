from collections import OrderedDict


def solve(requests: list[list[int]], block_size: int, capacity: int) -> list[int]:
    cache = OrderedDict()
    out = []
    for tokens in requests:
        n_full = len(tokens) // block_size
        keys = [tuple(tokens[: (j + 1) * block_size]) for j in range(n_full)]
        hits = 0
        j = 0
        while j < n_full and keys[j] in cache:
            cache.move_to_end(keys[j])
            hits += block_size
            j += 1
        for key in keys[j:]:
            cache[key] = True
            cache.move_to_end(key)
            while len(cache) > capacity:
                cache.popitem(last=False)
        out.append(hits)
    return out
