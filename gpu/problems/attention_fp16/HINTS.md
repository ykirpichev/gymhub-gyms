# Hints for attention_fp16

Each `## Hint` section is revealed one at a time by `gpu-gym hint attention_fp16`.

## Hint 1

Get a correct kernel first, without Tensor Cores: your `causal_attention` kernel with `const __half*` arguments, `__half2float` on every load and `__float2half` on the final store passes. Everything in between stays `float`.

## Hint 2

Now the scores on Tensor Cores. One warp owns 16 query rows `i0 … i0 + 15` of one group. For a key tile `j0`, loop `k` over `d` in steps of 16: `load_matrix_sync(a, Q + ((size_t)g * T + i0) * d + k, d)` as `matrix_a, row_major`, `load_matrix_sync(b, K + ((size_t)g * T + j0) * d + k, d)` as `matrix_b, col_major`, then `mma_sync(s, a, b, s)` into a `float` accumulator. Store it with `store_matrix_sync(S, s, 16, wmma::mem_row_major)` into 256 floats of shared memory and `__syncwarp()`.

## Hint 3

Lanes 0 to 15 each take one query row `r` of the stored tile: scale by `1/sqrt(d)`, set entries with `j0 + c > i0 + r` to `-INFINITY`, take the row maximum, `m_new = fmaxf(m[r], tile_max)`, `alpha[r] = expf(m[r] - m_new)`, overwrite the row with `expf(s - m_new)` and update `l[r] = l[r] * alpha[r] + sum`. Keep `m`, `l` and `alpha` in shared memory so that every lane can read them in the next step.

## Hint 4

For `P V` without Tensor Cores: keep `acc[16][d]` floats in shared memory. Lane `x` takes columns `x, x + 32, …` below `d`; for each of the 16 rows it computes `acc[r][col] * alpha[r] + sum over c of P[r][c] * __half2float(V[((size_t)g * T + j0 + c) * d + col])`. After the last key tile, write `__float2half(acc[r][col] / l[r])`.

## Hint 5

For `P V` on Tensor Cores: convert the 16 × 16 tile of probabilities to `__half` in shared memory and load it as `matrix_a`; load `V + ((size_t)g * T + j0) * d + c0` with leading dimension `d` as `matrix_b, row_major` for each 16-column slice `c0` of the output; keep one FP32 accumulator fragment per slice. Rescale the fragments only on the steps where some `alpha[r]` is not 1: store, multiply rows, load back.

## Hint 6

In Triton, start from your `causal_attention` kernel and drop `input_precision="ieee"`: `tl.dot` of two FP16 blocks accumulates in FP32 on Tensor Cores. Use `tl.dot(p.to(tl.float16), v)` for the second product and `tl.store(..., acc.to(tl.float16))` at the end. Keep `m_i`, `l_i` and `acc` as `tl.float32`.
