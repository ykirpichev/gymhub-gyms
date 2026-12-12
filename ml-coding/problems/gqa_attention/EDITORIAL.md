#### Approach

Expand the key and value heads with `np.repeat(…, Hq // G, axis=0)`: head `h` of the result is group `h // (Hq // G)`,
exactly the mapping in the statement. Then it is ordinary batched causal attention: one `H × T × T` score tensor,
`-inf` above the diagonal, a max-subtracted softmax, and a batched product with `V`.

`np.tile` instead of `np.repeat` is the bug to watch: it gives head `h` group `h % G`, which has the right shapes and
the wrong grouping.

#### At scale

Real kernels never materialize the repeated keys: each query head reads its group's keys directly, which is the point
of GQA (the cache and its bandwidth shrink by `Hq / G`). The diagonal row of the mask is never fully masked, so the
softmax never sees a row of only `-inf`; with left padding it can, and implementations then special-case it to zeros.

**Interview focus:** the head-to-group mapping, the mask, and stability.

#### Worked solution

```python
import numpy as np
from numpy.typing import ArrayLike, NDArray


def solve(q: ArrayLike, k: ArrayLike, v: ArrayLike) -> NDArray[np.float64]:
    queries = np.asarray(q, dtype=float)
    keys = np.asarray(k, dtype=float)
    values = np.asarray(v, dtype=float)
    hq, t, d = queries.shape
    rep = hq // keys.shape[0]
    expanded_keys = np.repeat(keys, rep, axis=0)
    expanded_values = np.repeat(values, rep, axis=0)
    s = queries @ expanded_keys.transpose(0, 2, 1) / np.sqrt(d)
    mask = np.triu(np.ones((t, t), dtype=bool), 1)
    s = np.where(mask, -np.inf, s)
    s = s - s.max(axis=-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=-1, keepdims=True)
    return p @ expanded_values
```
