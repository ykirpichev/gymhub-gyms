#### The idea
Row blocks, a loop over `K`, int8 and FP16 converted to FP32 in registers, scales last.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def int8_matvec_kernel(w, scale, x, y, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        cols = k + tl.arange(0, BLOCK_K)
        col_mask = cols < K
        wt = tl.load(w + rows[:, None].to(tl.int64) * K + cols[None, :],
                     mask=row_mask[:, None] & col_mask[None, :], other=0).to(tl.float32)
        xv = tl.load(x + cols, mask=col_mask, other=0.0).to(tl.float32)
        acc += tl.sum(wt * xv[None, :], axis=1)
    tl.store(y + rows, acc * tl.load(scale + rows, mask=row_mask), mask=row_mask)


def solve(W, scale, x, y, N, K):
    BN, BK = 16, 256
    int8_matvec_kernel[(triton.cdiv(N, BN),)](W, scale, x, y, N, K, BLOCK_N=BN, BLOCK_K=BK)
```

#### What it costs
`N K` bytes of weights plus small vectors.

#### Against torch.compile
No float copy of `W`: several times less traffic than eager.

#### Pitfalls
- Converting `W` to float in `solve` before the launch.
- Applying the scale per element inside the loop: correct but wasteful.
