#### Approach

Everything except the softmax is a matrix product, and for `C = A @ B` the gradients are `dA = dC @ Bᵀ` and `dB = Aᵀ @ dC`. Splitting and merging heads only move numbers, so their backward pass is each other.

For a softmax row, `∂p_i/∂s_j = p_i (δ_ij - p_j)`. Multiplying by the upstream row `g` and summing over `i` gives `p_j (g_j - Σ g_i p_i)`: subtract the weighted mean, then scale by `p`. Blocked positions have `p = 0` and get no gradient, so the backward pass never mentions the mask.

#### A solution

```python
import numpy as np
from numpy.typing import ArrayLike, NDArray


Floats = NDArray[np.float64]


def solve(
    x: ArrayLike,
    wq: ArrayLike,
    wk: ArrayLike,
    wv: ArrayLike,
    wo: ArrayLike,
    n_heads: int,
    grad_out: ArrayLike,
) -> tuple[Floats, dict[str, Floats]]:
    x, wq, wk, wv, wo, grad_out = (np.asarray(a, dtype=float) for a in (x, wq, wk, wv, wo, grad_out))
    T, D = x.shape
    d = D // n_heads

    def split(m: Floats) -> Floats:  # T x D -> H x T x d
        return m.reshape(T, n_heads, d).transpose(1, 0, 2)

    def merge(m: Floats) -> Floats:  # H x T x d -> T x D
        return m.transpose(1, 0, 2).reshape(T, D)

    q, k, v = split(x @ wq), split(x @ wk), split(x @ wv)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(d)
    scores = np.where(np.tri(T, dtype=bool), scores, -np.inf)
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    heads = merge(p @ v)
    out = heads @ wo

    d_heads = split(grad_out @ wo.T)
    dv = p.transpose(0, 2, 1) @ d_heads
    dp = d_heads @ v.transpose(0, 2, 1)
    ds = p * (dp - (dp * p).sum(axis=-1, keepdims=True)) / np.sqrt(d)
    dq = merge(ds @ k)
    dk = merge(ds.transpose(0, 2, 1) @ q)
    dv = merge(dv)
    grads = {
        "x": dq @ wq.T + dk @ wk.T + dv @ wv.T,
        "wq": x.T @ dq,
        "wk": x.T @ dk,
        "wv": x.T @ dv,
        "wo": heads.T @ grad_out,
    }
    return out, grads
```

#### What it costs

`O(T² D)` time in both directions, and `H · T²` numbers for `P`.

#### Pitfalls

- Reshaping `T × D` straight to `H × T × d`. The shapes fit and the numbers are mixed. The same mistake in the backward pass is as silent.
- Using `ds @ k` for `dk`. The key gradient needs the transpose: rows of `S` are queries, columns are keys.
- Forgetting `1 / sqrt(d)` on the way back.
- `-inf` reaching the gradient formula. `0 * inf` is NaN, so multiply by `p` and never by the masked scores.

#### Follow-up answers

- **Saved arrays.** `x`, `Q`, `K`, `V`, `P` and the merged heads. `P` dominates: with 32,768 tokens, 32 heads and 2 bytes per number it is 69 GB for one layer. Flash attention saves only the output and a few numbers per row, and recomputes blocks of `P` during the backward pass.
- **One dominant score.** That row of `P` is close to one-hot, so `p (g - Σ g p)` is close to 0 everywhere and `wq` and `wk` stop learning from it. The `1 / sqrt(d)` scaling exists to keep random initial scores away from this regime.
