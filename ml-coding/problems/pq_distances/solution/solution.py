import numpy as np


def solve(
    codebooks: list[list[list[float]]],
    vectors: list[list[float]],
    query: list[float],
) -> list[list[list[int]] | list[float]]:
    cb = [np.asarray(c, dtype=float) for c in codebooks]
    m = len(cb)
    w = cb[0].shape[1]
    x = np.asarray(vectors, dtype=float).reshape(-1, m, w)
    q = np.asarray(query, dtype=float).reshape(m, w)
    codes = []
    for item in x:
        codes.append([int(np.argmin(((cb[s] - item[s]) ** 2).sum(axis=1))) for s in range(m)])
    table = [((cb[s] - q[s]) ** 2).sum(axis=1) for s in range(m)]
    dist = [float(sum(table[s][code[s]] for s in range(m))) for code in codes]
    return [codes, dist]
