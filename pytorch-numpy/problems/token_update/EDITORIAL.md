The equal-weight shortcut uses a positive fraction of 2/3. The true fraction is 15/20. At 0.7 the two gradients have opposite signs.

| Reduction | Gradient | Updated bias |
|---|---|---|
| Equal weight per batch | +0.033333 | 0.843965 |
| Equal weight per token | −0.050000 | 0.852298 |

Summing loss in each group and dividing by the global valid count matches a single full-batch backward. Each backward can release its local graph before the next forward.

```python
import torch
from torch.nn import functional as F


def solve(bias: torch.Tensor, batches: list[torch.Tensor], optimizer: torch.optim.Optimizer) -> None:
    optimizer.zero_grad(set_to_none=True)
    count = sum(int(y.ne(-100).sum()) for y in batches)
    if not count:
        return
    for y in batches:
        logits = torch.stack([bias.new_zeros(()), bias]).expand(*y.shape, 2)
        total = F.cross_entropy(logits.reshape(-1, 2), y.flatten(), reduction="sum")
        (total / count).backward()
    optimizer.step()
```
