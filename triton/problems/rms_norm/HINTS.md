# Hints for RMSNorm

Each `## Hint` section is revealed one at a time by `gpu-gym hint rms_norm`.

## Hint 1

In Triton, one program per row with `BLOCK_SIZE = next_power_of_2(cols)` already keeps the row in registers: `x = tl.load(...)`, `ms = tl.sum(x * x, axis=0) / cols`, then store `x * tl.rsqrt(ms + eps) * w`.

## Hint 2

Masked lanes must load `0.0`, so they add nothing to the sum of squares.

## Hint 3

For 4096 columns, `num_warps=8` spreads the row over more threads.
