A boundary is an index into the prefix array. In the example the boundaries `[0, 2, 2, 4]` select `[0, 7, 7, 13]`. Adjacent differences give `[7, 0, 6]`. Equal boundaries naturally produce zero. Work and space are linear in the number of samples plus the batch size.

```python
import torch

def solve(values: list[int], lengths: list[int]) -> list[int]:
    x = torch.tensor(values, dtype=torch.long)
    n = torch.tensor(lengths, dtype=torch.long)
    prefix = torch.cat([x.new_zeros(1), x.cumsum(0)])
    bounds = torch.cat([n.new_zeros(1), n.cumsum(0)])
    return prefix[bounds].diff().tolist()
```
