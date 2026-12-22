# Hints for int4_matvec

Each `## Hint` section is revealed one at a time by `gpu-gym hint int4_matvec`.

## Hint 1

First version: one thread per row. For each `n`, read `W[row + n / 2]`, shift by 4 if `n` is odd, mask with 15, subtract 8, and multiply by `x[n]` and by `scale[m * (N / 32) + n / 32]`.

## Hint 2

One warp per row next. Let lane `l` take weights `l`, `l + 32`, ... and add the lanes with `__shfl_down_sync` at the end.

## Hint 3

Let a lane take 8 neighbouring weights with one 32-bit load. Weight `i` of the word `w` is `(int)(w >> (4 * i) & 15) - 8`. Load the matching 8 values of `x` as two `float4`.

## Hint 4

Add up the 8 products without the scale, then multiply their sum by the group's `scale` once. Word `i` of a row belongs to group `i / 4`.
