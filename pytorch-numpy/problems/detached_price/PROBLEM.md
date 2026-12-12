# A discount with a frozen branch

A pricing model uses a frozen copy of the current price as its discount factor.

```python
import torch

price = torch.tensor(4.0, requires_grad=True)
discount = price.detach() / 2
total = price * discount
total.backward()
print(price.grad)
```

**What number is in `price.grad`?**
