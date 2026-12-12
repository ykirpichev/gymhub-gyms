def solve(
    sizes_mb: list[float],
    ready_ms: list[float],
    cap_mb: float,
    mb_per_ms: float,
) -> list[float | list[list[int]]]:
    buckets, current, total = [], [], 0.0
    for i in range(len(sizes_mb) - 1, -1, -1):
        current.append(i)
        total += sizes_mb[i]
        if total >= cap_mb:
            buckets.append(current)
            current, total = [], 0.0
    if current:
        buckets.append(current)
    t = 0.0
    for bucket in buckets:
        start = max(t, max(ready_ms[i] for i in bucket))
        t = start + sum(sizes_mb[i] for i in bucket) / mb_per_ms
    last_ready = max(ready_ms) if ready_ms else 0.0
    return [buckets, float(t), float(t - last_ready)]
