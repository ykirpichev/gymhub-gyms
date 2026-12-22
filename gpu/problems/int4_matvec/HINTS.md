# Hints for int4_matvec

Each `## Hint` section is revealed one at a time by `gpu-gym hint int4_matvec`.

## Hint 1

First version: one thread per row. For each `n`, read `W[row + n / 2]`, shift by 4 if `n` is odd, mask with 15, subtract 8, and multiply by `x[n]` and by `scale[m * (N / 32) + n / 32]`.

## Hint 2

One warp per row next. Let lane `l` take groups `l`, `l + 32`, ... and add the lanes with `__shfl_down_sync` at the end.

## Hint 3

Load a group as one `uint4`. Each of its four 32-bit words holds 8 weights: weight `i` of a word is `(int)(w >> (4 * i) & 15) - 8`. Load the matching 8 values of `x` as two `float4`.

## Hint 4

Add up a group without its scale, then multiply the group's sum by `scale` once. That is one extra multiply for 32 weights.
