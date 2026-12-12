import math


def solve(mem_bytes, util, weight_bytes, layers, kv_heads, head_dim, kv_bytes, context):
    per_token = 2 * layers * kv_heads * head_dim * kv_bytes
    free = mem_bytes * util - weight_bytes
    if free <= 0:
        return 0
    return int(math.floor(free / (per_token * context)))
