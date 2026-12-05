# Hints for FP16 causal attention on Tensor Cores

Each `## Hint` section is revealed one at a time by `gpu-gym hint attention_fp16`.

## Hint 1

In Triton, start from your `causal_attention` kernel and drop `input_precision="ieee"`: `tl.dot` of two FP16 blocks accumulates in FP32 on Tensor Cores. Use `tl.dot(p.to(tl.float16), v)` for the second product and `tl.store(..., acc.to(tl.float16))` at the end. Keep `m_i`, `l_i` and `acc` as `tl.float32`.

## Hint 2

Use `BLOCK_D = d`: every test has `d` a multiple of 16 and at most 128.

## Hint 3

Pick `BLOCK_N` to divide `T` (64 when it does, else 16) and process the diagonal tile with the mask, the others without.
