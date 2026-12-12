# One hook, two paths

A debugging hook records the gradient arriving at a shared activation before it reaches the parameter.

```python
import torch

x = torch.tensor(2., requires_grad=True)
h = 3 * x
seen: list[float] = []

def record(g: torch.Tensor) -> None:
    seen.append(g.item())

h.register_hook(record)
(h.square() + 4 * h).backward()
print(seen[0])
```

**What gradient does the hook record?**
