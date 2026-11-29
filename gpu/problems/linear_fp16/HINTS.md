# Hints for linear_fp16

Each `## Hint` section is revealed one at a time by `gpu-gym hint linear_fp16`.

## Hint 1

Start from your `gemm_fp16` kernel: one warp per 16 × 16 tile of the output, `wmma::fragment`s for a, b and an FP32 accumulator, a loop over `K` in steps of 16. Change only the load of the second operand: `wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;` and `wmma::load_matrix_sync(bf, W + (size_t)n0 * K + k, K);`.

## Hint 2

For the epilogue, give every warp of the block 256 floats of shared memory: `__shared__ float out[WARPS][256];`. After the loop, `wmma::store_matrix_sync(out[warp], acc, 16, wmma::mem_row_major);` then `__syncwarp();`. Lane `l` handles elements `e = l * 8 … l * 8 + 7`: row `e / 16`, column `e % 16`.

## Hint 3

Each lane writes `Y[(m0 + row) * N + n0 + col] = __float2half(fmaxf(out[warp][e] + b[n0 + col], 0.0f));`. Eight consecutive elements are half a row of the tile, so a lane's writes are 16 contiguous bytes.

## Hint 4

To stage tiles: a block of 4 × 4 warps computes a 64 × 64 output tile. Per K step of 16 it needs a 64 × 16 tile of `X` and a 64 × 16 tile of `W` (both read along rows, both coalesced). Load them into `__shared__ __half xs[64][16], ws[64][16];`, `__syncthreads()`, then each warp calls `load_matrix_sync` on the shared arrays (leading dimension 16) instead of global memory, and `__syncthreads()` again before the next load.

## Hint 5

In Triton the whole exercise is a few lines on top of the matmul tutorial: `acc += tl.dot(x, tl.trans(w))` with FP16 blocks gives an FP32 accumulator; then `acc + bias[None, :]`, `tl.maximum(acc, 0)`, `.to(tl.float16)` and one `tl.store`.
