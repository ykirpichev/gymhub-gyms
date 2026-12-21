A boundary is an index into the prefix array. In the example the boundaries `[0, 2, 2, 4]` select `[0, 7, 7, 13]`. Adjacent differences give `[7, 0, 6]`. Equal boundaries naturally produce zero. Work and space are linear in the number of samples plus the batch size.

The padded example needs 10 million entries. Two scans use 10,001 sample prefix entries and 1,001 boundaries. One gather and one difference finish the job in linear work without a Python loop.

```python
import torch


def solve(values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    prefix = torch.cat([values.new_zeros(1), values.cumsum(0)])
    bounds = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
    return prefix[bounds].diff()
```
