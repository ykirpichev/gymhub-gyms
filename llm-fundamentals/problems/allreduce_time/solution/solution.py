def solve(size_bytes, gpus, bandwidth, latency):
    if gpus <= 1:
        return 0.0
    steps = 2 * (gpus - 1)
    return steps * (latency + size_bytes / gpus / bandwidth) * 1000
