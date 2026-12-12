import numpy as np


def solve(
    x_control: list[float],
    y_control: list[float],
    x_treat: list[float],
    y_treat: list[float],
) -> list[float]:
    xc, yc = np.asarray(x_control, float), np.asarray(y_control, float)
    xt, yt = np.asarray(x_treat, float), np.asarray(y_treat, float)
    x = np.concatenate([xc, xt])
    y = np.concatenate([yc, yt])
    vx = x.var()
    theta = 0.0 if vx == 0 else float(np.mean((x - x.mean()) * (y - y.mean())) / vx)
    adj = y - theta * (x - x.mean())
    nc = len(xc)
    raw = yt.mean() - yc.mean()
    cuped = adj[nc:].mean() - adj[:nc].mean()
    vy = y.var()
    reduction = 0.0 if vy == 0 else 1.0 - adj.var() / vy
    return [float(raw), float(cuped), float(reduction)]
