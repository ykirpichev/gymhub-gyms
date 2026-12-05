# Hints for FP16 matmul on Tensor Cores

Each `## Hint` section is revealed one at a time by `gpu-gym hint gemm_fp16`.

## Hint 1

Triton: grid over `(cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))`, offsets `rm`, `rn`, `rk`; loop over K loading `a = tl.load(A + rm[:, None] * K + (k + rk)[None, :])` and `b` likewise, `acc += tl.dot(a, b)`, and store `acc` into `C`. Start with `BLOCK_M = BLOCK_N = 128`, `BLOCK_K = 32`, `num_warps = 4`, `num_stages = 3`, then tune.

## Hint 2

`tl.dot` on FP16 blocks uses Tensor Cores and accumulates in FP32 when you pass an FP32 accumulator: `acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)`.

## Hint 3

`C` is FP32: store `acc` as it is. Rounding it to FP16 first can miss the tolerance for large `K`.
