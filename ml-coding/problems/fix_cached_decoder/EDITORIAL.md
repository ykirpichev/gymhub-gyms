#### The bugs

1. **Heads shared in the wrong order.** `np.tile` gives key heads `0, 1, 0, 1`; the model was trained with `0, 0, 1, 1`. This one is wrong even without a cache, but only when `1 < n_kv_heads < n_heads`.
2. **Positions restart.** `np.arange(T)` numbers each chunk from 0. RoPE depends on the distance between query and key, so every later token sees its past at wrong distances.
3. **The mask ignores the past.** `np.tri(T, total)` lets row `i` see positions `0 .. i`. A single new token then sees only the first token of the sequence. The diagonal has to move right by `past`.
4. **A float16 cache.** Keys and values lose all but about 3 digits when they are stored. Text still looks fine, but results depend on what came from the cache, and ties between tokens flip.

#### A solution

```python
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray


Floats = NDArray[np.float64]


class Weights(TypedDict):
    wte: list[list[float]]
    wq: list[list[float]]
    wk: list[list[float]]
    wv: list[list[float]]
    wo: list[list[float]]


def rope(x: Floats, positions: NDArray[np.int64], base: float) -> Floats:
    """Rotate pairs (2i, 2i + 1) of x, shaped heads x T x d, by position * base ** (-2i / d)."""
    d = x.shape[-1]
    angle = positions[:, None] * base ** (-np.arange(0, d, 2) / d)
    cos, sin = np.cos(angle), np.sin(angle)
    out = np.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * cos - x[..., 1::2] * sin
    out[..., 1::2] = x[..., 0::2] * sin + x[..., 1::2] * cos
    return out


class Decoder:
    def __init__(self, w: Weights, n_heads: int, n_kv_heads: int, max_len: int, base: float = 10000.0) -> None:
        self.w = {name: np.asarray(value, dtype=float) for name, value in w.items()}
        self.n_heads, self.n_kv_heads, self.base = n_heads, n_kv_heads, base
        self.d = self.w["wq"].shape[1] // n_heads
        shape = (n_kv_heads, max_len, self.d)
        self.keys = np.zeros(shape)
        self.values = np.zeros(shape)
        self.length = 0

    def feed(self, tokens: list[int]) -> Floats:
        w, T = self.w, len(tokens)
        x = w["wte"][tokens]

        def split(m: Floats, heads: int) -> Floats:
            return m.reshape(T, heads, self.d).transpose(1, 0, 2)

        past, total = self.length, self.length + T
        positions = np.arange(past, total)
        q = rope(split(x @ w["wq"], self.n_heads), positions, self.base)
        self.keys[:, past:total] = rope(split(x @ w["wk"], self.n_kv_heads), positions, self.base)
        self.values[:, past:total] = split(x @ w["wv"], self.n_kv_heads)
        self.length = total

        share = self.n_heads // self.n_kv_heads
        k = np.repeat(self.keys[:, :total], share, axis=0)
        v = np.repeat(self.values[:, :total], share, axis=0)
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(self.d)
        mask = np.tri(T, total, past, dtype=bool)  # row i sees positions 0 .. past + i
        scores = np.where(mask, scores, -np.inf)
        p = np.exp(scores - scores.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        merged = (p @ v).transpose(1, 0, 2).reshape(T, -1)
        return (x + merged @ w["wo"]) @ w["wte"].T

    def truncate(self, n: int) -> None:
        self.length = n
```

`truncate` was correct. Entries beyond `length` are never read, and the next `feed` overwrites them.

#### How to find them

Hold everything fixed except one thing. One chunk with `n_kv_heads == n_heads` is right to about 3 digits. Reducing `n_kv_heads` exposes bug 1. Going from one chunk to several exposes 2 and 3 together. What remains is the error of the very first run: 3 digits and no more points to precision, so read dtypes instead of formulas.

#### Follow-up answers

- **The passing test.** The first generated token comes from the prefill logits, which is a single chunk. Bugs 2 and 3 need a second `feed`.
- **In a real engine.** Compare the log probabilities of greedy output with a full forward pass over prompt and output, for random chunk sizes, batch neighbours and truncations. Compare numbers, not text: text can agree by luck. Allow a tolerance that fits the dtype, since batched GPU kernels do not add in a fixed order.
