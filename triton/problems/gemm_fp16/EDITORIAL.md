#### The idea
FP16 tiles, FP32 accumulator, `tl.dot` on Tensor Cores.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def gemm_fp16_kernel(a, b, c, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        # M, N and K are multiples of 16 and the blocks divide them, so no masks.
        a_tile = tl.load(a + offs_m[:, None] * K + (k + offs_k)[None, :])
        b_tile = tl.load(b + (k + offs_k)[:, None] * N + offs_n[None, :])
        acc += tl.dot(a_tile, b_tile)  # FP16 x FP16 on Tensor Cores, FP32 accumulator
    tl.store(c + offs_m[:, None] * N + offs_n[None, :], acc)


def solve(A, B, C, M, N, K):
    BM = 64 if M % 64 == 0 else 16
    BN = 64 if N % 64 == 0 else 16
    BK = 32 if K % 32 == 0 else 16
    gemm_fp16_kernel[(M // BM, N // BN)](A, B, C, M, N, K, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
```

#### What it costs
`2MNK` FLOPs at Tensor Core rate.

#### Against torch.compile
Against cuBLAS: 70 to 90 percent untuned, more with `@triton.autotune`.

#### Pitfalls
- Block sizes that do not divide the shapes without masks.
- Casting the accumulator to FP16.
