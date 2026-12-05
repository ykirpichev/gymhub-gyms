# Hints for FP16 linear layer with a fused epilogue

Each `## Hint` section is revealed one at a time by `gpu-gym hint linear_fp16`.

## Hint 1

In Triton the whole exercise is a few lines on top of the matmul tutorial: `acc += tl.dot(x, tl.trans(w))` with FP16 blocks gives an FP32 accumulator; then `acc + bias[None, :]`, `tl.maximum(acc, 0)`, `.to(tl.float16)` and one `tl.store`.

## Hint 2

`W` is `N × K`: the tile for output columns `offs_n` is `w + offs_n[:, None] * K + (k + offs_k)[None, :]`.

## Hint 3

`b` is FP32; add it to the FP32 accumulator before the cast.
