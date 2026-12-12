#### Approach

Sum the squares of every element of every tensor, take one square root, and scale everything by the same factor. One
factor for all tensors keeps the direction of the update and only shortens it. PyTorch's `clip_grad_norm_` does the
same and returns the pre-clip norm, which is the number to log: spikes in it are the first sign of instability.

#### Pitfalls

- A norm per tensor (that is a different algorithm, and it changes the direction).
- Clipping before gradient accumulation is finished, or before unscaling in mixed precision: clip the true,
  complete gradient.

**Interview focus:** global versus per-tensor clipping; what you log.

#### Worked solution

```python
import numpy as np


Gradient = list["float | Gradient"]


def solve(grads: list[Gradient], max_norm: float) -> list[float | list[Gradient]]:
    arrays = [np.asarray(g, dtype=float) for g in grads]
    norm = float(np.sqrt(sum(float((a * a).sum()) for a in arrays)))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-6)
        arrays = [a * scale for a in arrays]
    return [norm, [a.tolist() for a in arrays]]
```
