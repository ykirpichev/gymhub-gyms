#### Approach

Encoding is an independent nearest-centroid search in each sub-space. The asymmetric distance then never touches the
items' floats: one `m × K` table per query, and each item's distance is `m` table lookups. With `m = 96` and `K = 256`
the table is 24,576 floats, it sits in L1 or in SIMD registers (FAISS's fast-scan uses 4-bit codes so that a table row
fits in a register), and scanning a billion codes becomes feasible.

The approximation error comes from quantizing the items only; quantizing the query too (symmetric distance) adds a
second error and is rarely used. **OPQ** rotates the space first so that the sub-spaces carry balanced variance, and
**IVF-PQ** encodes the residual to the cell's centroid instead of the raw vector, which is how billion-scale indexes
are built.

**Interview focus:** memory per vector, the lookup table, and where the error comes from.

#### Worked solution

```python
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
```
