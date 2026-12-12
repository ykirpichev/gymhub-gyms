import math


def _z(x1, n1, x2, n2):
    p = (x1 + x2) / (n1 + n2)
    if p <= 0 or p >= 1:
        return 0.0
    return (x2 / n2 - x1 / n1) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))


def solve(
    n_c: int,
    conv_c: int,
    n_t: int,
    conv_t: int,
    err_c: int,
    err_t: int,
) -> list[float | str]:
    e = (n_c + n_t) / 2
    chi2 = (n_c - e) ** 2 / e + (n_t - e) ** 2 / e
    if chi2 > 10.83:
        return ["invalid", 0.0]
    pc, pt = conv_c / n_c, conv_t / n_t
    lift = 0.0 if pc == 0 else pt / pc - 1
    if _z(err_c, n_c, err_t, n_t) > 1.645:
        return ["guardrail", lift]
    z = _z(conv_c, n_c, conv_t, n_t)
    if z >= 1.96:
        return ["launch", lift]
    if z <= -1.96:
        return ["worse", lift]
    return ["flat", lift]
