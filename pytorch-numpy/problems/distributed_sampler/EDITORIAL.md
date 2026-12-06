#### A solution
```python
import math


def solve(n, num_replicas, rank, drop_last):
    indices = list(range(n))
    num_samples = n // num_replicas if drop_last else math.ceil(n / num_replicas)
    total = num_samples * num_replicas
    if drop_last:
        indices = indices[:total]
    elif total > n:
        padding = total - n
        indices += (indices * math.ceil(padding / n))[:padding]
    return indices[rank:total:num_replicas]
```

These are the steps `torch.utils.data.DistributedSampler.__iter__` performs when `shuffle=False`. With
`shuffle=True`, it first permutes the indices with a generator seeded by `seed + epoch`, identical on every
rank, so the ranks still split one permutation and never overlap.

#### Pitfalls
- Taking contiguous blocks (`indices[rank * k:(rank + 1) * k]`) instead of a stride: also disjoint, but not what
  the sampler does, so results will not match a run that uses it.
- Padding with `indices[:padding]` only: fails when the padding is longer than the list.
