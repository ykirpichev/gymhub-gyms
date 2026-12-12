from typing import Literal


def solve(
    n_params: float,
    bytes_per_param: float,
    kv_bytes_per_token: int,
    batch: int,
    context: int,
    bandwidth: float,
    peak: float,
) -> list[float | Literal["memory", "compute"]]:
    """Return [milliseconds, bottleneck]."""
    pass
