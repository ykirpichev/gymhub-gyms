# Hints for int8-weight matmul (w8a16)

Each `## Hint` section is revealed one at a time by `gpu-gym hint w8a16_matmul`.

## Hint 1

Start from `linear_fp16`: the same loop, with `wt = tl.load(...)` on the int8 pointer and `tl.dot(xt, tl.trans(wt.to(tl.float16)))`.

## Hint 2

Apply `scale` after the loop: `acc * tl.load(scale + offs_n)[None, :]`, then `.to(tl.float16)` and store.

## Hint 3

For `M = 64` the weights dominate: a larger `BLOCK_K` and `num_stages=3` or 4 keep more weight loads in flight.
