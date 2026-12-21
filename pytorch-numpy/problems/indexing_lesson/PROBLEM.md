# Indexing in one page

**Three people vote for the same photo. Why does its counter go up only once?**

A basic slice returns a view. Indexing every axis of a NumPy array with integers gives a scalar. **Advanced indexing** (integer arrays, boolean masks) returns a copy, and its shape follows the index arrays:

```python
import numpy as np

x = np.arange(20).reshape(4, 5)
x[[0, 2, 3]]                    # rows 0, 2, 3: shape (3, 5)
x[[0, 2], [1, 4]]               # elements (0, 1) and (2, 4): shape (2,)
x[np.arange(4), [4, 0, 1, 2]]   # one element per row: shape (4,)
x[x % 2 == 0]                   # a mask flattens: shape (10,)
```

Picking one element per row, at a column given per row, is everywhere: the log-probability of the right class in a loss, the score of a chosen token. The row index and the class index together select a vector. In contrast, both gather operations below keep the singleton column. Subtracting an `(n,)` vector from an `(n, 1)` column would silently produce an `(n, n)` grid. Remove only the column axis, even for a batch of one.

```python
import numpy as np
import torch

for n in (1, 3):
    x = np.arange(n * 4).reshape(n, 4)
    idx = np.array([2, 0, 1])[:n]
    vector = x[np.arange(n), idx]
    column = np.take_along_axis(x, idx[:, None], axis=1)
    picked = torch.from_numpy(x).gather(1, torch.from_numpy(idx)[:, None])
    assert column.shape == picked.shape == (n, 1)
    assert vector.shape == picked.squeeze(1).shape == (n,)
    assert vector.tolist() == column[:, 0].tolist() == picked.squeeze(1).tolist()
```

The reverse, **scatter**, writes or accumulates values at indices. Beware repeated indices:

```python
import numpy as np

ids = [0, 0, 2]
buffered = np.zeros(3, dtype=int)
counted = np.zeros_like(buffered)
buffered[ids] += 1
np.add.at(counted, ids, 1)
assert buffered.tolist() == [1, 0, 1]
assert counted.tolist() == [2, 0, 1]
```

The first update reads both copies of bin zero before writing either result. The second applies each increment to the current value. Both counters start at zero. Reusing the first counter for the second update would give `[3, 0, 2]`.

In PyTorch the accumulating versions are `index_add_`, `scatter_add_` and `scatter_reduce_`, and `torch.bincount` counts. A segment sum (sum the rows of each group) is a scatter-add; so is the backward of an embedding lookup, and so is combining the outputs of a mixture-of-experts layer.

> [!WARNING]
> On a GPU, scatter-add uses atomics, so the order of additions varies and floating-point results can differ slightly between runs. `torch.use_deterministic_algorithms(True)` makes such operations deterministic or raises an error.
