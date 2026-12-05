# Hints for top-2 moe router

Each `## Hint` section is revealed one at a time by `gpu-gym hint moe_router`.

## Hint 1

One program per block of tokens: `rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)`, `cols = tl.arange(0, BLOCK_E)`, and a 2D load with `other=float("-inf")`.

## Hint 2

The index of the maximum: `tl.min(tl.where(x == m[:, None], cols[None, :], BLOCK_E), axis=1)`. For the second choice, set the first choice's column to `-inf` and repeat.

## Hint 3

Store `ids` as `tl.int32`. `weights` and `ids` are `T × 2` row-major: the pair of token `t` is at `2t` and `2t + 1`.
