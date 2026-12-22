#### Approach

Every layer returns its output together with a `back` closure that holds what it needs. The forward pass collects the closures and the backward pass calls them in reverse. Each layer can then be gradient-checked alone, and the model function contains only the wiring: residuals, the loss shift, and the tied embedding.

- **Residuals.** `y = x + f(x)` gives `dx = dy + back(dy)`. The same `dx` variable carries the gradient down the residual stream.
- **Loss.** The last position has no target, so its row of `d_logits` stays 0.
- **Tied embedding.** `wte` is a table on the way in and a matrix on the way out, and the two gradients add. `np.add.at` is needed on the way in because an id can occur many times.

#### A solution

```python
from collections.abc import Callable
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray


Floats = NDArray[np.float64]
Backward = Callable[[Floats], tuple]  # output gradient -> input gradient, then parameter gradients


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


def layernorm(z: Floats, g: Floats, b: Floats) -> tuple[Floats, Backward]:
    centered = z - z.mean(axis=-1, keepdims=True)
    std = np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-5)
    unit = centered / std

    def back(d: Floats) -> tuple[Floats, Floats, Floats]:
        up = d * g
        d_z = (up - up.mean(axis=-1, keepdims=True) - unit * (up * unit).mean(axis=-1, keepdims=True)) / std
        return d_z, (d * unit).sum(axis=(0, 1)), d.sum(axis=(0, 1))

    return unit * g + b, back


def attention(z: Floats, p: dict[str, Floats], n_heads: int) -> tuple[Floats, Backward]:
    B, T, D = z.shape
    d = D // n_heads

    def split(m: Floats) -> Floats:
        return m.reshape(B, T, n_heads, d).swapaxes(1, 2)

    def merge(m: Floats) -> Floats:
        return m.swapaxes(1, 2).reshape(B, T, D)

    q, k, v = split(z @ p["wq"]), split(z @ p["wk"]), split(z @ p["wv"])
    scores = np.where(np.tri(T, dtype=bool), q @ k.swapaxes(-1, -2) / np.sqrt(d), -np.inf)
    a = np.exp(scores - scores.max(axis=-1, keepdims=True))
    a /= a.sum(axis=-1, keepdims=True)
    heads = merge(a @ v)

    def back(d_out: Floats) -> tuple[Floats, dict[str, Floats]]:
        up = split(d_out @ p["wo"].T)
        d_a = up @ v.swapaxes(-1, -2)
        d_s = a * (d_a - (d_a * a).sum(axis=-1, keepdims=True)) / np.sqrt(d)
        dq, dk, dv = merge(d_s @ k), merge(d_s.swapaxes(-1, -2) @ q), merge(a.swapaxes(-1, -2) @ up)
        grads = {name: np.einsum("bti,btj->ij", z, g) for name, g in (("wq", dq), ("wk", dk), ("wv", dv))}
        grads["wo"] = np.einsum("bti,btj->ij", heads, d_out)
        return dq @ p["wq"].T + dk @ p["wk"].T + dv @ p["wv"].T, grads

    return heads @ p["wo"], back


def mlp(z: Floats, p: dict[str, Floats]) -> tuple[Floats, Backward]:
    u = z @ p["w1"] + p["b1"]
    c = np.sqrt(2 / np.pi)
    t = np.tanh(c * (u + 0.044715 * u**3))
    act = 0.5 * u * (1 + t)

    def back(d_out: Floats) -> tuple[Floats, dict[str, Floats]]:
        slope = 0.5 * (1 + t) + 0.5 * u * (1 - t**2) * c * (1 + 3 * 0.044715 * u**2)
        d_u = (d_out @ p["w2"].T) * slope
        grads = {
            "w1": np.einsum("bti,btj->ij", z, d_u),
            "b1": d_u.sum(axis=(0, 1)),
            "w2": np.einsum("bti,btj->ij", act, d_out),
            "b2": d_out.sum(axis=(0, 1)),
        }
        return d_u @ p["w1"].T, grads

    return act @ p["w2"] + p["b2"], back


def solve(tokens: list[list[int]], w: Weights, n_heads: int) -> tuple[float, dict]:
    ids = np.asarray(tokens, dtype=int)
    B, T = ids.shape
    wte, wpe = np.asarray(w["wte"], dtype=float), np.asarray(w["wpe"], dtype=float)
    blocks = [{name: np.asarray(value, dtype=float) for name, value in block.items()} for block in w["blocks"]]

    x = wte[ids] + wpe[:T]
    tape = []
    for p in blocks:
        normed, back_ln1 = layernorm(x, p["ln1_g"], p["ln1_b"])
        y, back_attention = attention(normed, p, n_heads)
        x = x + y
        normed, back_ln2 = layernorm(x, p["ln2_g"], p["ln2_b"])
        y, back_mlp = mlp(normed, p)
        x = x + y
        tape.append((back_ln1, back_attention, back_ln2, back_mlp))
    h, back_lnf = layernorm(x, np.asarray(w["lnf_g"], dtype=float), np.asarray(w["lnf_b"], dtype=float))
    logits = h @ wte.T

    # Loss over positions 0 .. T-2; the last position predicts nothing.
    shifted = logits[:, :-1] - logits[:, :-1].max(axis=-1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    pick = np.arange(B)[:, None], np.arange(T - 1), ids[:, 1:]
    count = B * (T - 1)
    loss = float(-log_p[pick].sum() / count)
    d_logits = np.zeros_like(logits)
    d_logits[:, :-1] = np.exp(log_p)
    d_logits[pick] -= 1
    d_logits /= count

    d_wte = np.einsum("btv,btd->vd", d_logits, h)
    dx, lnf_g, lnf_b = back_lnf(d_logits @ wte)
    grads = []
    for back_ln1, back_attention, back_ln2, back_mlp in reversed(tape):
        d_normed, mlp_grads = back_mlp(dx)
        d_in, ln2_g, ln2_b = back_ln2(d_normed)
        dx = dx + d_in
        d_normed, attention_grads = back_attention(dx)
        d_in, ln1_g, ln1_b = back_ln1(d_normed)
        dx = dx + d_in
        grads.append({"ln1_g": ln1_g, "ln1_b": ln1_b, "ln2_g": ln2_g, "ln2_b": ln2_b, **attention_grads, **mlp_grads})
    np.add.at(d_wte, ids, dx)
    d_wpe = np.zeros_like(wpe)
    d_wpe[:T] = dx.sum(axis=0)
    return loss, {"wte": d_wte, "wpe": d_wpe, "lnf_g": lnf_g, "lnf_b": lnf_b, "blocks": grads[::-1]}
```

#### What it costs

The backward pass costs about twice the forward pass. Memory grows with layers · tokens for the saved activations, plus the attention weights.

#### Debugging in order

1. Zero blocks: only `wte`, `wpe` and the final norm. Check `wte` in a row that occurs as an input, one that occurs only as a target, and one that never occurs.
2. One block with `wo` and `w2` set to 0. Its gradients except those two must then be 0.
3. One block, then two. If one is right and two is wrong, a residual is wired incorrectly.

#### Pitfalls

- `d_wte[ids] += dx` keeps one contribution per repeated id.
- Dividing by `B · T` instead of `B · (T - 1)`. All gradients are then off by the same factor, which looks like a slightly wrong learning rate and nothing else.
- Dropping the `u` term of the GELU derivative. The error is small near 0, so check large inputs too.

#### Follow-up answers

- **A billion parameters.** Check directions, not entries. For a random direction `r`, compare `(f(w + h r) - f(w - h r)) / 2h` with `grad · r`. Two forward passes test all parameters together. Do it in float64 on a small configuration of the same code.
- **Checkpointing.** At the block boundary. Keep only `x` before each block, drop its closures, and rerun the block's forward pass just before its backward pass. The cost is one extra forward pass, and memory for activations falls from all blocks to one.
