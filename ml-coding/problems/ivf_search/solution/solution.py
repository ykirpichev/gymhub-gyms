import numpy as np


def solve(
    centroids: list[list[float]],
    cells: list[list[int]],
    vectors: list[list[float]],
    query: list[float],
    nprobe: int,
    k: int,
) -> list[int]:
    c = np.asarray(centroids, dtype=float)
    x = np.asarray(vectors, dtype=float)
    q = np.asarray(query, dtype=float)
    dc = ((c - q) ** 2).sum(axis=1)
    probe = sorted(range(len(c)), key=lambda i: (dc[i], i))[:nprobe]
    ids = [i for cell in probe for i in cells[cell]]
    dist = {i: float(((x[i] - q) ** 2).sum()) for i in ids}
    return sorted(ids, key=lambda i: (dist[i], i))[:k]
