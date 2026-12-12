import math


def solve(
    mem_bytes: float,
    util: float,
    weight_bytes: float,
    layers: int,
    kv_heads: int,
    head_dim: int,
    kv_bytes: int,
    context: int,
) -> int:
    per_token = 2 * layers * kv_heads * head_dim * kv_bytes
    free = mem_bytes * util - weight_bytes
    if free <= 0:
        return 0
    return int(math.floor(free / (per_token * context)))
