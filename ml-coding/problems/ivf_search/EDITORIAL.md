#### Approach

Two levels of exact search: first over the `nlist` centroids to choose cells, then over the items in those cells. The
cost is `nlist + nprobe · N / nlist` distance computations instead of `N`; with `nlist ≈ √N` both terms are about
`√N`.

The third and fourth tests show the failure mode: a query on the border of two cells whose true nearest neighbour sits
in the other cell. Raising `nprobe` fixes it at the cost of speed. In production you sweep `nprobe` and plot recall@k
against latency, and you pick the cheapest point that meets the recall target.

**Interview focus:** where IVF loses recall, and the `nprobe` trade-off.

#### Worked solution

```python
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
```
