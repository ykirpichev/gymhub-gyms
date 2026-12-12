def solve(params_billion: float, world_size: int, gpu_gb: float) -> list[int | list[float]]:
    p = float(params_billion)
    n = world_size
    per_stage = [16 * p, 4 * p + 12 * p / n, 2 * p + 14 * p / n, 16 * p / n]
    first_fit = next((stage for stage, gb in enumerate(per_stage) if gb <= gpu_gb), -1)
    return [per_stage, first_fit]
