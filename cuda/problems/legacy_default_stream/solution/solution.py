def solve(ops: list[list[int]]) -> list[int]:
    last = {}
    latest = 0
    default_end = 0
    out = []
    for stream, duration in ops:
        if stream == 0:
            start = latest
        else:
            start = max(last.get(stream, 0), default_end)
        end = start + duration
        last[stream] = end
        latest = max(latest, end)
        if stream == 0:
            default_end = end
        out.append(end)
    return out
