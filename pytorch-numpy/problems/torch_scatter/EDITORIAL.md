Each weight contributes once to its destination. Both repeated votes receive the upstream value at class 2. This is the reverse of a gather. A differentiable one-hot reduction also works, at the cost of a `B × N × k` intermediate.

```python
import torch


def solve(ids: torch.Tensor, weights: torch.Tensor, k: int) -> torch.Tensor:
    result = weights.new_zeros((len(ids), k))
    return result.scatter_add_(1, ids, weights)
```
