def solve(tiles: int, load: int, math: int, stages: int) -> int:
    load_end, math_end = [], []
    for t in range(tiles):
        start = load_end[t - 1] if t else 0
        if t >= stages:
            start = max(start, math_end[t - stages])
        load_end.append(start + load)
        begin = load_end[t]
        if t:
            begin = max(begin, math_end[t - 1])
        math_end.append(begin + math)
    return math_end[-1] if math_end else 0
