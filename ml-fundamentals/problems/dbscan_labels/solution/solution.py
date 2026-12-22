import numpy as np


def solve(points, eps, min_points):
    P = np.asarray(points, dtype=np.int64).reshape(-1, 2)
    near = [np.flatnonzero(((P - p) ** 2).sum(axis=1) <= eps * eps) for p in P]
    core = np.array([len(n) >= min_points for n in near], dtype=bool)
    labels = np.full(len(P), -1)
    clusters = 0
    for i in np.flatnonzero(core):
        if labels[i] >= 0:
            continue
        labels[i] = clusters
        stack = [i]
        while stack:
            reached = near[stack.pop()]
            new = reached[core[reached] & (labels[reached] < 0)]
            labels[new] = clusters
            stack.extend(new)
        clusters += 1
    out = labels.copy()
    for i in np.flatnonzero(~core):
        cores = near[i][core[near[i]]]
        if len(cores):
            out[i] = labels[cores].min()
    return out.tolist()
