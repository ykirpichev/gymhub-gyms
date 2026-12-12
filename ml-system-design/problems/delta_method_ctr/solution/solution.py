import numpy as np


def solve(clicks: list[int], views: list[int]) -> list[float]:
    c = np.asarray(clicks, float)
    v = np.asarray(views, float)
    n = len(c)
    mc, mv = c.mean(), v.mean()
    var_c = c.var(ddof=1)
    var_v = v.var(ddof=1)
    cov = float(np.cov(c, v)[0, 1])
    var = (var_c / mv ** 2 - 2 * mc * cov / mv ** 3 + mc ** 2 * var_v / mv ** 4) / n
    return [float(c.sum() / v.sum()), float(np.sqrt(max(var, 0.0)))]
