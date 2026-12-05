#### The idea
A block of outputs per program and a loop over the taps, accumulating shifted loads of `A` times one weight.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def conv1d_kernel(a, w, c, n_out, k, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_out
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for j in range(0, k):
        acc += tl.load(a + offs + j, mask=mask, other=0.0) * tl.load(w + j)
    tl.store(c + offs, acc, mask=mask)


def solve(A, W, C, N, K):
    n_out = N - K + 1
    BLOCK = 256
    conv1d_kernel[(triton.cdiv(n_out, BLOCK),)](A, W, C, n_out, K, BLOCK=BLOCK)
```

#### What it costs
Each input is read about `K` times from cache but once from memory: about 8 bytes per output plus the filter.

#### Against torch.compile
The library path is general; this one-channel case is where a direct kernel is faster.

#### Pitfalls
- Masking with `offs < N`: the last `K - 1` outputs do not exist.
- Flipping the filter: this is cross-correlation, as in deep learning frameworks.
