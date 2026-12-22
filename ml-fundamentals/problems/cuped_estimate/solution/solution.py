import numpy as np


def solve(before, after, arm):
    known = [v for v in before if v is not None]
    fill = sum(known) / len(known) if known else 0.0
    x = np.array([fill if v is None else v for v in before], float)
    y, arm = np.asarray(after, float), np.asarray(arm)

    dx, dy = x.copy(), y.copy()
    for a in (0, 1):
        dx[arm == a] -= x[arm == a].mean()
        dy[arm == a] -= y[arm == a].mean()
    spread = float(dx @ dx)
    theta = float(dx @ dy) / spread if spread > 1e-12 else 0.0

    def effect(v):
        v0, v1 = v[arm == 0], v[arm == 1]
        se = np.sqrt(v0.var(ddof=1) / len(v0) + v1.var(ddof=1) / len(v1))
        return [float(v1.mean() - v0.mean()), float(se)]

    return [*effect(y), *effect(y - theta * (x - x.mean())), theta]
