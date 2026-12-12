#### Approach

This is the decoder block of the transformer track with GPT-2's choices: LayerNorm with a bias instead of RMSNorm,
learned absolute positions instead of RoPE, a GELU MLP with biases instead of SwiGLU, and the unembedding tied to the
embedding (`logits = h @ wte.T`). Keep the same skeleton: embed, loop over blocks with two residual additions each,
final norm, project.

Build it in this order and test each stage: the zero-block model first (the first test), then one block with one head,
then two heads, then a stack. The one-token test exercises the mask's edge (a single position attends only to itself).

#### Pitfalls

- Forgetting the final LayerNorm before the unembedding: the logits are off by a per-row scale and shift.
- `wpe[tokens]` instead of `wpe[0:T]`: positions indexed by token id.
- Using exact GELU (`erf`) when the model was trained with the `tanh` approximation, or the reverse: differences of
  about `1e-3`, enough to fail a reference comparison and to look like a different bug.

**Interview focus:** the full data flow, the tied unembedding, and a testing plan.

**Follow-ups:** How would you generate text with it? (Greedy or sampled decoding over the last row of logits, with a
KV cache so each step only processes the new token.) Count its parameters as a function of `V`, `D`, `F` and the
number of blocks.

#### Worked solution

```python
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray


class Block(TypedDict):
    ln1_g: list[float]
    ln1_b: list[float]
    wq: list[list[float]]
    wk: list[list[float]]
    wv: list[list[float]]
    wo: list[list[float]]
    ln2_g: list[float]
    ln2_b: list[float]
    w1: list[list[float]]
    b1: list[float]
    w2: list[list[float]]
    b2: list[float]


class Weights(TypedDict):
    wte: list[list[float]]
    wpe: list[list[float]]
    lnf_g: list[float]
    lnf_b: list[float]
    blocks: list[Block]


FloatArray = NDArray[np.float64]


def solve(tokens: list[int], w: Weights, n_heads: int) -> NDArray[np.float64]:
    def a(v: list[float] | list[list[float]]) -> FloatArray:
        return np.asarray(v, dtype=np.float64)

    wte, wpe = a(w["wte"]), a(w["wpe"])
    t = len(tokens)
    x = wte[np.asarray(tokens)] + wpe[:t]
    dm = x.shape[1]
    d = dm // n_heads

    def ln(z: FloatArray, g: list[float], b: list[float]) -> FloatArray:
        mu = z.mean(axis=-1, keepdims=True)
        var = ((z - mu) ** 2).mean(axis=-1, keepdims=True)
        return (z - mu) / np.sqrt(var + 1e-5) * a(g) + a(b)

    def split(z: FloatArray) -> FloatArray:
        return z.reshape(t, n_heads, d).transpose(1, 0, 2)

    mask = np.triu(np.ones((t, t), dtype=bool), 1)
    for blk in w["blocks"]:
        n = ln(x, blk["ln1_g"], blk["ln1_b"])
        q, k, v = split(n @ a(blk["wq"])), split(n @ a(blk["wk"])), split(n @ a(blk["wv"]))
        s = np.where(mask, -np.inf, q @ k.transpose(0, 2, 1) / np.sqrt(d))
        p = np.exp(s - s.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        x = x + (p @ v).transpose(1, 0, 2).reshape(t, dm) @ a(blk["wo"])
        h = ln(x, blk["ln2_g"], blk["ln2_b"]) @ a(blk["w1"]) + a(blk["b1"])
        h = 0.5 * h * (1 + np.tanh(np.sqrt(2 / np.pi) * (h + 0.044715 * h ** 3)))
        x = x + h @ a(blk["w2"]) + a(blk["b2"])
    return ln(x, w["lnf_g"], w["lnf_b"]) @ wte.T
```
