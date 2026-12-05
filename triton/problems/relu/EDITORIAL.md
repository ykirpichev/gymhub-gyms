#### The idea
Load a block, clamp it at zero, store it.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def relu_kernel(a, c, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(a + offs, mask=mask)
    tl.store(c + offs, tl.maximum(x, 0.0), mask=mask)


def solve(A, C, N):
    BLOCK = 1024
    relu_kernel[(triton.cdiv(N, BLOCK),)](A, C, N, BLOCK=BLOCK)
```

#### What it costs
8 bytes per element (one read, one write). Memory-bound.

#### Against torch.compile
A tie is the right result: there is nothing left to fuse in one elementwise op.

#### Pitfalls
- Writing `C = torch.relu(A)` in `solve` instead of launching the kernel: it rebinds a name and writes nothing.
- Forgetting the mask on the store.
