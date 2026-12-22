#### The idea
LoRA freezes `W` and learns a low-rank update `ΔW = s·BA`, with `A` of shape `r × in` and `B` of shape `out × r`.
In the forward pass, never build `BA`: compute `(x Aᵀ) Bᵀ`, two thin matmuls through an `r`-wide bottleneck. To
deploy, fold the update into the weight once, `W + s·BA`, and the adapter costs nothing at inference.

```mermaid
flowchart LR
    X["x (N × in)"] --> W["frozen W: x Wᵀ + b"]
    X --> A["A: x Aᵀ (N × r)"]
    A --> B["B: · Bᵀ (N × out)"]
    B --> S["× alpha / r"]
    W --> Y["y"]
    S --> Y
```

#### A solution
```python
import numpy as np
from numpy.typing import NDArray


def solve(
    x: list[list[float]],
    W: list[list[float]],
    b: list[float],
    A: list[list[float]],
    B: list[list[float]],
    alpha: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, int]:
    inputs, base, bias, down, up = (np.asarray(v, dtype=np.float64) for v in (x, W, b, A, B))
    if inputs.ndim != 2 or base.ndim != 2 or down.ndim != 2 or up.ndim != 2 or bias.ndim != 1:
        raise ValueError("x, W, A, B must be 2-D and b 1-D")
    out_f, in_f = base.shape
    r = down.shape[0]
    if r < 1 or inputs.shape[1] != in_f or bias.shape[0] != out_f or down.shape[1] != in_f or up.shape != (out_f, r):
        raise ValueError("inconsistent shapes")
    scale = alpha / r
    y = inputs @ base.T + bias + scale * ((inputs @ down.T) @ up.T)
    W_merged = base + scale * (up @ down)
    return y, W_merged, r * (in_f + out_f), out_f * in_f
```

#### What it costs
The adapter path costs `N·r·(in + out)` multiplies against `N·in·out` for the frozen layer: for `in = out = 4096` and
`r = 8`, under 0.4% extra. Building `BA` first costs `out·in·r` regardless of `N`, which only pays off when you merge.
Memory is where LoRA wins: optimizer state (Adam's two moments) exists only for `A` and `B`. `B` is initialised to zero,
so training starts exactly at the pretrained model.

#### Pitfalls
- Scaling by `alpha` instead of `alpha / r`, which makes the effective learning rate change with the rank.
- Forming `B @ A` in the forward pass of every step.
- Shape mistakes: `A` maps `in → r`, `B` maps `r → out`, so `ΔW = B @ A`, not `A @ B`.
- Counting biases in the parameter totals.

#### Follow-up answers

- **How many trainable parameters does rank 8 add to a 4096 × 4096 layer?** `8 · (4096 + 4096) = 65,536`, about 0.4% of the 16.8 million frozen weights.
- **Why initialize B to zero?** The adapter then adds exactly 0, so training starts at the pretrained model. `A` stays random: with both at 0, neither would receive a gradient.
- **Merge the adapter into the weight, or keep it separate? When would you do each?** Merge for serving a single adapter, since it removes the extra products. Keep it separate to switch adapters per request over one base model, or when the base is quantized and merging would round the update away.
