#### Approach

A broadcast input was *used* once per position it was stretched over, so its gradient is the sum of the upstream
gradient over those positions. Two kinds of axes were stretched: leading axes the input did not have at all, and
axes where it had size 1. Sum the first kind away, then sum the second kind with `keepdims=True` so that the size-1
axes stay. The result has exactly the input's shape, which is the invariant every gradient must satisfy.

#### Pitfalls

- Summing size-1 axes without `keepdims` gives the right numbers in the wrong shape; the next broadcast in the
  backward pass then goes wrong silently.
- An axis where both sizes are 1 must not be summed (nothing to sum, but `keepdims` handling differs).

**Interview focus:** knowing *why* the gradient is a sum, and keeping the shape invariant.

#### Worked solution

```python
import numpy as np
from numpy.typing import ArrayLike, NDArray


def solve(grad: ArrayLike, shape: list[int]) -> NDArray[np.float64]:
    g = np.asarray(grad, dtype=float)
    extra = g.ndim - len(shape)
    if extra > 0:
        g = g.sum(axis=tuple(range(extra)))
    axes = tuple(i for i, n in enumerate(shape) if n == 1 and g.shape[i] != 1)
    if axes:
        g = g.sum(axis=axes, keepdims=True)
    return g.reshape(shape)
```
