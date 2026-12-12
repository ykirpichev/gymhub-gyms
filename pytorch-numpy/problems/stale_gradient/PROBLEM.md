# The step that overshot

A one-weight model tries to reach zero. Its training loop skips a line between steps.

```python
import torch

w = torch.tensor(4.0, requires_grad=True)
opt = torch.optim.SGD([w], lr=0.25)
for _ in range(2):
    w.square().backward()
    opt.step()
print(w.item())
```

**What weight remains after the second update?**
