Use the same coordinate pair to select the label and the weight. Every valid vote contributes exactly once, so each row must sum to the weight of its valid votes. Work is O(BN + Bk), including the output. The keys only need space for valid votes.

```python
import numpy as np

def solve(labels: list[list[int]], weights: list[list[float]], k: int) -> list[list[float]]:
    ids = np.asarray(labels, dtype=np.int64)
    w = np.asarray(weights, dtype=float)
    row, col = np.nonzero(ids >= 0)
    keys = row * k + ids[row, col]
    sums = np.bincount(keys, weights=w[row, col], minlength=len(ids) * k)
    return sums.reshape(len(ids), k).tolist()
```

In PyTorch you can also replace each padding ID with zero and **its weight** with zero, then call `scatter_add_` along dimension 1. Changing just the ID gives class zero the padding weight.
