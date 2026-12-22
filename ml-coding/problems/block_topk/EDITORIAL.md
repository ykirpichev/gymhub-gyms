#### Keep a consistent order

After each block the retained IDs are the best `k` seen so far. Every discarded item already ranks behind at least `k` retained items. New documents can only push it farther down. A common tie rule makes this argument work across shards.

A row-wise contraction keeps the feature reduction independent of block size. Sorting at most `B + k` candidates per block costs `O((B + k) log(B + k))` per merge, plus `O(ND)` total scoring work. Auxiliary storage is `O(BD + k)`.

#### Worked solution

```python
import numpy as np


def solve(query: list[float], docs: list[list[float]], k: int, block_size: int) -> list[int]:
    """Return k document IDs ordered by decreasing dot product, then increasing ID."""
    if k == 0:
        return []
    q = np.asarray(query, dtype=np.float64)
    winners = np.empty(0, dtype=np.intp)
    scores = np.empty(0, dtype=np.float64)
    for start in range(0, len(docs), block_size):
        block = np.asarray(docs[start:start + block_size], dtype=np.float64)
        ids = np.arange(start, start + len(block), dtype=np.intp)
        candidates = np.concatenate((winners, ids))
        values = np.concatenate((scores, np.einsum("ij,j->i", block, q)))
        order = np.lexsort((candidates, -values))[:k]
        winners, scores = candidates[order], values[order]
    return winners.tolist()
```

#### Follow-up answers

- **If a shard sends its local top `k`, can the global search ever need its next result? State the tie rule your argument relies on.** No. A row outside its shard's top `k` has `k` rows of the same shard ahead of it. They are ahead of it globally too, as long as every shard uses the same total order: score descending, then id ascending.
