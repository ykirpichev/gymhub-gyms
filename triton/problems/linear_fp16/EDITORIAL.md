#### The idea
FP16 GEMM, then bias, ReLU and the FP16 cast in registers.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def linear_fp16_kernel(x, w, b, y, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        xt = tl.load(x + offs_m[:, None] * K + (k + offs_k)[None, :])
        wt = tl.load(w + offs_n[:, None] * K + (k + offs_k)[None, :])  # W is N x K: one row per output
        acc += tl.dot(xt, tl.trans(wt))
    # The epilogue: bias, ReLU and the cast to FP16 as the tile leaves registers.
    acc = tl.maximum(acc + tl.load(b + offs_n)[None, :], 0.0)
    tl.store(y + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float16))


def solve(X, W, b, Y, M, N, K):
    BM = 64 if M % 64 == 0 else 16
    BN = 64 if N % 64 == 0 else 16
    BK = 32 if K % 32 == 0 else 16
    linear_fp16_kernel[(M // BM, N // BN)](X, W, b, Y, M, N, K, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK)
```

#### What it costs
`2MNK` FLOPs plus one write of `Y`.

#### Against torch.compile
One less pass over `Y` than GEMM plus a separate epilogue.

#### Pitfalls
- Using `W` as `K × N`.
- Casting to FP16 before adding the bias.
