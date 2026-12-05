#### The idea
An FP16 GEMM whose second operand is loaded as int8 and converted in registers; scale in the epilogue.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def w8a16_kernel(x, wq, scale, y, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        xt = tl.load(x + offs_m[:, None] * K + (k + offs_k)[None, :])
        wt = tl.load(wq + offs_n[:, None].to(tl.int64) * K + (k + offs_k)[None, :])   # int8, 1 byte per weight
        acc += tl.dot(xt, tl.trans(wt.to(tl.float16)))   # int8 values are exact in FP16
    # The scale is per output column, so it factors out of the sum: apply it once, here.
    acc = acc * tl.load(scale + offs_n)[None, :]
    tl.store(y + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float16))


def solve(X, Wq, scale, Y, M, N, K):
    BM = 64 if M % 64 == 0 else 16
    BN = 64 if N % 64 == 0 else 16
    BK = 64 if K % 64 == 0 else 16
    w8a16_kernel[(M // BM, N // BN)](X, Wq, scale, Y, M, N, K, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
```

#### What it costs
`N K` bytes of weights plus `2MK + 2MN` for the activations; `2MNK` FLOPs.

#### Against torch.compile
No FP16 copy of the weights: about 3x less weight traffic than dequantize-then-GEMM.

#### Pitfalls
- Dequantizing in `solve` before the launch: that is the baseline you are trying to beat.
- Applying the scale to `X` or inside the loop.
- 32-bit overflow of `n * K` for 11008 × 4096 weights: use 64-bit offsets.
