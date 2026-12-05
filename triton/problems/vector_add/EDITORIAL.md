#### The idea
Each program loads one masked block of `A` and of `B`, adds them, and stores one masked block of `C`.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(a, b, c, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(c + offs, tl.load(a + offs, mask=mask) + tl.load(b + offs, mask=mask), mask=mask)


def solve(A, B, C, N):
    BLOCK = 1024
    add_kernel[(triton.cdiv(N, BLOCK),)](A, B, C, N, BLOCK=BLOCK)
```

#### What it costs
12 bytes per element and one FLOP, so the time is `12 N / bandwidth`. For `N = 2^24` that is about 0.1 ms on a 2 TB/s card.

#### Against torch.compile
`torch.compile` generates the same one-pass kernel. Expect to tie, not to win; anything well below the copy peak means a block that is too small.

#### Pitfalls
- A missing mask: the last program reads and writes past the end of the tensors.
- A block size that is not a power of two: `tl.arange` refuses it.
- Passing `BLOCK` positionally without `tl.constexpr` in the kernel signature.
