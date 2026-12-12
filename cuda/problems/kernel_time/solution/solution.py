def solve(flops: int, bytes: int, peak_tflops: float, bw_tbs: float) -> list[float | str]:
    compute = flops / (peak_tflops * 1e12) * 1e6
    memory = bytes / (bw_tbs * 1e12) * 1e6
    if compute > memory:
        return [round(compute, 2), "compute"]
    return [round(memory, 2), "memory"]
