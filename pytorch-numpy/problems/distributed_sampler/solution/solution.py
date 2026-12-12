import math


def solve(n: int, num_replicas: int, rank: int, drop_last: bool) -> list[int]:
    indices = list(range(n))
    if drop_last:
        num_samples = n // num_replicas
    else:
        num_samples = math.ceil(n / num_replicas)
    total = num_samples * num_replicas
    if drop_last:
        indices = indices[:total]
    else:
        padding = total - n
        if padding and indices:
            reps = math.ceil(padding / len(indices))
            indices = indices + (indices * reps)[:padding]
    return indices[rank:total:num_replicas]
