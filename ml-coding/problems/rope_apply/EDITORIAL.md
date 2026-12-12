#### Approach

The rotation is applied to every pair independently, so the whole thing is two elementwise expressions on the even and
odd slices. The angle grid is the outer product of the positions and the frequencies; precomputing its cosines and
sines once per sequence length is what every implementation does (the "RoPE cache").

#### Why it gives relative positions

A rotation by `mθ` followed by a dot product with a vector rotated by `nθ` is a dot product rotated by `(m − n)θ`. So
`q_m · k_n` is a function of the content and of `m − n` only. Low-index pairs rotate fast (local position), high-index
pairs slowly (long range). Context extension methods (position interpolation, NTK scaling, YaRN) all work by changing
`base` or rescaling `m` so that the slow pairs do not see angles they never saw in training.

**Interview focus:** interleaved versus half-split pairing; applying RoPE to `q` and `k` only.

#### Worked solution

```python
import numpy as np
from numpy.typing import NDArray


def solve(x: list[list[float]], positions: list[int], base: float) -> NDArray[np.float64]:
    inputs = np.asarray(x, dtype=float)
    d = inputs.shape[1]
    theta = base ** (-2.0 * np.arange(d // 2) / d)
    ang = np.asarray(positions, dtype=float)[:, None] * theta[None, :]
    c, s = np.cos(ang), np.sin(ang)
    even, odd = inputs[:, 0::2], inputs[:, 1::2]
    out = np.empty_like(inputs)
    out[:, 0::2] = even * c - odd * s
    out[:, 1::2] = even * s + odd * c
    return out
```
