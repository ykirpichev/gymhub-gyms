#### The idea
Per-program `tl.sum`, then one `tl.atomic_add` per program into the zeroed output.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def sum_kernel(a, out, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(a + offs, mask=offs < n, other=0.0)
    tl.atomic_add(out, tl.sum(x, axis=0))


def solve(A, out, N):
    BLOCK = 4096
    out.zero_()
    sum_kernel[(triton.cdiv(N, BLOCK),)](A, out, N, BLOCK=BLOCK)
```

#### What it costs
4 bytes per element read; memory-bound.

#### Against torch.compile
Compiled PyTorch uses a two-stage reduction without atomics. Tie it with large blocks.

#### Pitfalls
- Forgetting `out.zero_()`: the result includes whatever was in `out`.
- Masked lanes loading without `other=0.0`.
