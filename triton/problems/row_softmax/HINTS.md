# Hints for row softmax

Each `## Hint` section is revealed one at a time by `gpu-gym hint row_softmax`.

## Hint 1

`row = tl.program_id(0)`, `offs = tl.arange(0, BLOCK)`, `mask = offs < cols`. Load with `other=float("-inf")` so masked lanes do not change the max and add `exp(-inf) = 0` to the sum.

## Hint 2

Subtract `tl.max(x, axis=0)` before `tl.exp`. Without it, a row with values near 100 overflows.

## Hint 3

For very long rows the block would not fit in registers. Then loop over the row in chunks: one pass for an online max and sum, one pass to write.
