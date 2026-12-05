def solve(kernels):
    if not kernels:
        return [0, 0]
    spans = sorted(kernels)
    busy = gap = 0
    cur_start, cur_end = spans[0]
    for start, end in spans[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            busy += cur_end - cur_start
            gap = max(gap, start - cur_end)
            cur_start, cur_end = start, end
    busy += cur_end - cur_start
    return [busy, gap]
