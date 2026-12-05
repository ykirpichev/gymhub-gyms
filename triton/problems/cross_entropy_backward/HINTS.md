# Hints for cross-entropy backward

Each `## Hint` section is revealed one at a time by `gpu-gym hint cross_entropy_backward`.

## Hint 1

Copy the chunked online max and sum from `cross_entropy`. Keep them per lane and combine them at the end with `tl.max` and a rescaled `tl.sum`.

## Hint 2

Second loop: `g = tl.exp(x - row_max) * (1 / (total * rows))`, then `g -= tl.where(cols == target, 1 / rows, 0.0)`.

## Hint 3

The test with logits near 1000 overflows `exp` without the max subtraction.
