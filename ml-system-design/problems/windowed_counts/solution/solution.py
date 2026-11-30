def solve(events, size, lateness):
    watermark = float("-inf")
    counts = {}
    dropped = 0
    for t, key in events:
        start = (t // size) * size
        if start + size <= watermark:
            dropped += 1
        else:
            counts[(key, start)] = counts.get((key, start), 0) + 1
        watermark = max(watermark, t - lateness)
    rows = [[k, s, c] for (k, s), c in sorted(counts.items())]
    return [rows, dropped]
