# Hints for residual add + rmsnorm

Each `## Hint` section is revealed one at a time by `gpu-gym hint add_rms_norm`.

## Hint 1

Start from your `rms_norm`: load `x` and `r`, `s = x + r`, `tl.store` it to `H`, then normalize `s` as before.

## Hint 2

The rows of the benchmark are 4096 wide: `BLOCK = 4096` and `num_warps=8` keeps one row per program in registers.

## Hint 3

Measure against the floor of 16 bytes per element (two reads, two writes) and the copy peak.
