#### The idea
Tiles of `C` per program, a loop over `K` with `tl.dot` in IEEE FP32, one store.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel(a, b, c, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a_tile = tl.load(a + offs_m[:, None] * K + (k + offs_k)[None, :],
                         mask=(offs_m[:, None] < M) & ((k + offs_k)[None, :] < K), other=0.0)
        b_tile = tl.load(b + (k + offs_k)[:, None] * N + offs_n[None, :],
                         mask=((k + offs_k)[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a_tile, b_tile, input_precision="ieee")  # TF32 would miss the 1e-3 tolerance
    tl.store(c + offs_m[:, None] * N + offs_n[None, :], acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def solve(A, B, C, M, N, K):
    BM, BN, BK = 64, 64, 32
    matmul_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](A, B, C, M, N, K, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
```

#### What it costs
`2MNK` FLOPs; with `64 × 64` tiles each element of `A` and `B` is loaded `N/64` and `M/64` times.

#### Against torch.compile
cuBLAS is the bar; get within reach, then see the GEMM track of the CUDA course for why it is hard to pass.

#### Pitfalls
- TF32 by default.
- Masks that forget the `K` tail: the `17 × 13 @ 13 × 19` test has partial tiles in all three dimensions.
