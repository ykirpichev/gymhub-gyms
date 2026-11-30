import math


def solve(base_errors, base_n, canary_errors, canary_n, min_n, z_crit):
    if canary_n < min_n:
        return "wait"
    p = (base_errors + canary_errors) / (base_n + canary_n)
    if p <= 0 or p >= 1:
        return "promote"
    pb = base_errors / base_n
    pc = canary_errors / canary_n
    z = (pc - pb) / math.sqrt(p * (1 - p) * (1 / base_n + 1 / canary_n))
    return "rollback" if z > z_crit else "promote"
