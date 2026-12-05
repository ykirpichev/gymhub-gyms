# Hints for relu

Each `## Hint` section is revealed one at a time by `gpu-gym hint relu`.

## Hint 1

Load with `mask=mask`, apply `tl.maximum(x, 0.0)`, store with the same mask.

## Hint 2

Keep the constant a float: `0.0`, so the comparison stays in float32.

## Hint 3

If you are close to the copy peak, you are done. Otherwise try a larger `BLOCK` and `num_warps=8`.
