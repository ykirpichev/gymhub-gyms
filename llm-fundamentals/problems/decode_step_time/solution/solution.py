def solve(
    n_params: float,
    bytes_per_param: float,
    kv_bytes_per_token: int,
    batch: int,
    context: int,
    bandwidth: float,
    peak: float,
) -> list[float | str]:
    mem = (n_params * bytes_per_param + batch * context * kv_bytes_per_token) / bandwidth
    comp = 2 * n_params * batch / peak
    return [max(mem, comp) * 1000, "memory" if mem >= comp else "compute"]
