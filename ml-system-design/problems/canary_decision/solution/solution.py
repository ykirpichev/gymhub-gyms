import math
from typing import Literal


def solve(
    base_errors: int,
    base_n: int,
    canary_errors: int,
    canary_n: int,
    min_n: int,
    z_crit: float,
) -> Literal["wait", "promote", "rollback"]:
    if canary_n < min_n:
        return "wait"
    p = (base_errors + canary_errors) / (base_n + canary_n)
    if p <= 0 or p >= 1:
        return "promote"
    pb = base_errors / base_n
    pc = canary_errors / canary_n
    z = (pc - pb) / math.sqrt(p * (1 - p) * (1 / base_n + 1 / canary_n))
    return "rollback" if z > z_crit else "promote"
