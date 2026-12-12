import math


def solve(
    dau: int,
    requests_per_user: int,
    peak_factor: float,
    candidates: int,
    us_per_candidate: float,
    cores_per_server: int,
    utilization: float,
) -> list[float]:
    peak_qps = dau * requests_per_user / 86400 * peak_factor
    cores = peak_qps * candidates * us_per_candidate / 1e6
    servers = math.ceil(cores / (cores_per_server * utilization) - 1e-9)
    return [peak_qps, servers]
