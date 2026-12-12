#### Approach

Write it in the order of the data flow and keep each line's shape in mind:

1. `n = rms(x, g1)`: `T × D`.
2. `Q, K, V`: `T × D` each, split to `H × T × d`.
3. Scores `H × T × T`, causal mask, stable softmax, `P @ V`: `H × T × d`.
4. Merge to `T × D`, project with `wo`, **add to `x`**.
5. `n2 = rms(h, g2)`, SwiGLU, **add to `h`**.

The first test turns both branches off (zero `wo` and a zero gate, since `silu(0) = 0`) and checks that the residual
stream passes through untouched: a cheap structural test that catches a missing residual or a norm applied to the
stream itself. The last test has one token, which can only attend to itself, so its attention output is just its own
value vector projected.

#### Pitfalls

- Splitting heads with `reshape(H, T, d)`: right shape, wrong numbers. Comparing the one-head and two-head results is
  how you catch it (they must differ, and the one-head result must match single-head attention).
- Normalizing the residual stream in place, so that the addition uses the normalized `x`.
- Softmax over the wrong axis (queries instead of keys): the rows of `P` must sum to 1.

**Interview focus:** shapes at every step, the two residual additions, the causal mask.

**Follow-ups:** Where does RoPE go? (On `Q` and `K` after the split.) What would you cache for decoding? (`K` and `V`
per layer, `H × T × d` each.) What changes for training? (Dropout, and saving activations for backward.)

#### Worked solution

```python
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray


class Weights(TypedDict):
    g1: list[float]
    g2: list[float]
    wq: list[list[float]]
    wk: list[list[float]]
    wv: list[list[float]]
    wo: list[list[float]]
    w_gate: list[list[float]]
    w_up: list[list[float]]
    w_down: list[list[float]]


FloatArray = NDArray[np.float64]


def solve(x: list[list[float]], w: Weights, n_heads: int) -> NDArray[np.float64]:
    inputs = np.asarray(x, dtype=float)
    weights = {key: np.asarray(val, dtype=float) for key, val in w.items()}
    t, dm = inputs.shape
    d = dm // n_heads

    def rms(z: FloatArray, g: FloatArray) -> FloatArray:
        return z / np.sqrt((z * z).mean(axis=-1, keepdims=True) + 1e-6) * g

    def split(z: FloatArray) -> FloatArray:
        return z.reshape(t, n_heads, d).transpose(1, 0, 2)

    n = rms(inputs, weights["g1"])
    q, k, v = split(n @ weights["wq"]), split(n @ weights["wk"]), split(n @ weights["wv"])
    s = q @ k.transpose(0, 2, 1) / np.sqrt(d)
    s = np.where(np.triu(np.ones((t, t), dtype=bool), 1), -np.inf, s)
    s = s - s.max(axis=-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=-1, keepdims=True)
    att = (p @ v).transpose(1, 0, 2).reshape(t, dm) @ weights["wo"]
    h = inputs + att
    n2 = rms(h, weights["g2"])
    gate = n2 @ weights["w_gate"]
    mlp = (gate * np.exp(-np.logaddexp(0.0, -gate)) * (n2 @ weights["w_up"])) @ weights["w_down"]
    return h + mlp
```
