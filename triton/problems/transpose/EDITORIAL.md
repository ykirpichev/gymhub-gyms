#### The idea
Load a 2D tile of `A`, store the same values to `C` at `C[n, m]`.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def transpose_kernel(a, c, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tile = tl.load(a + offs_m[:, None] * N + offs_n[None, :], mask=mask)
    # C is N x M: element (n, m) of C is element (m, n) of A.
    tl.store(c + offs_n[None, :] * M + offs_m[:, None], tile, mask=mask)


def solve(A, C, M, N):
    BM, BN = 32, 32
    transpose_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](A, C, M, N, BLOCK_M=BM, BLOCK_N=BN)
```

#### What it costs
8 bytes per element. Memory-bound; the question is only whether both sides are coalesced.

#### Against torch.compile
A tie with the compiled copy is the goal.

#### Pitfalls
- Mixing up `M` and `N` in the store address.
- A 1D mask on a 2D tile: rows past `M` or columns past `N` read garbage.
