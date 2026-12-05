# Hints for matrix multiply

Each `## Hint` section is revealed one at a time by `gpu-gym hint matmul`.

## Hint 1

Triton: accumulate in `acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)`, loop over `K` in steps of `BLOCK_K`, load masked tiles of `a` and `b`, and add `tl.dot(a_tile, b_tile)`. By default `tl.dot` uses TF32 for float32 inputs, and that fails this problem's `1e-3` tolerance. Pass `input_precision="ieee"`.

## Hint 2

Masks on both tiles: `A` needs `offs_m < M` and `k + offs_k < K`, `B` needs `k + offs_k < K` and `offs_n < N`. Masked values load as `0.0`.

## Hint 3

Block sizes are at least 16 in each dimension for `tl.dot`. Try `64 × 64 × 32` with `num_warps=4` and `num_stages=3`, then `@triton.autotune` over a few configurations.
