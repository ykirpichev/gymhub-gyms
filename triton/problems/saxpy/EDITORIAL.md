#### The idea
One masked block per program: load `A` and `B`, one fused multiply-add, store `C`.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def saxpy_kernel(a, b, c, alpha, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(a + offs, mask=mask)
    y = tl.load(b + offs, mask=mask)
    tl.store(c + offs, alpha * x + y, mask=mask)


def solve(A, B, C, alpha, N):
    BLOCK = 1024
    saxpy_kernel[(triton.cdiv(N, BLOCK),)](A, B, C, alpha, N, BLOCK=BLOCK)
```

#### What it costs
12 bytes per element; `12 N / bandwidth`.

#### Against torch.compile
Compiled PyTorch already fuses this. Tie it.

#### Pitfalls
- Turning `alpha` into a tensor and loading it: unnecessary, and a pointer is not a float.
- Results that differ from eager PyTorch in the last bit: the fused multiply-add rounds once. The tolerance allows it.
