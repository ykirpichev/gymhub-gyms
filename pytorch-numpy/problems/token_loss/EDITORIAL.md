Cross-entropy expects the class axis second here. Its summed reduction stays connected to the logits, even with no valid token. The derivative at a valid position is the probability vector minus a one-hot target, divided by the valid count. A padded position contributes exactly zero.

```python
import torch
from torch.nn import functional as F


def solve(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    total = F.cross_entropy(logits.transpose(1, 2), targets, reduction="sum", ignore_index=-100)
    return total / targets.ne(-100).sum().clamp_min(1)
```
