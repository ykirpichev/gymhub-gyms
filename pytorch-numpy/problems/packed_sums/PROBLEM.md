# Sum packed sequences in PyTorch

Where does the second sequence end if it contains no samples?

Implement `solve(values, lengths)`. Both arguments are one-dimensional `torch.int64` tensors on the same device. Nonnegative lengths sum to the number of samples. Return a tensor shaped like `lengths` with the same dtype and device. Every empty sequence contributes zero. Both tensors can be empty. All prefix and sequence sums fit in signed 64-bit integers.

```python
import torch

values = torch.tensor([3, 4, 8, -2])
lengths = torch.tensor([2, 0, 2])
assert solve(values, lengths).tolist() == [7, 0, 6]
```

**Vectorization challenge.** Replace a per-sequence loop with a scan and indexed reads. For 1,000 sequences with lengths `[10000, 0, …, 0]`, how many entries would a padded matrix allocate? Compare that with the sample prefix and the sequence boundaries.
