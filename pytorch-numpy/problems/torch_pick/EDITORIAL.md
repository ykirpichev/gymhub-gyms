The log of a rounded probability can be infinite. Compute log probabilities directly and reserve a legal column for ignored tokens. Discard its value after gathering. The index shape `(N, 1)` yields one output column even when N is one.

```python
import torch


def solve(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    ignore = targets == -100
    safe = targets.masked_fill(ignore, 0)
    picked = logits.log_softmax(1).gather(1, safe[:, None]).squeeze(1)
    return picked.masked_fill(ignore, 0)
```
