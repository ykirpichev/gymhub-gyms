# Hints for llama_block

Each `## Hint` section is revealed one at a time by `gpu-gym hint llama_block`.

## Hint 1

Write `matmul(A, B, C, M, N, K)` as a host function that launches your kernel, and call it seven times. Do the same for the others. `solve` then reads like the formula.

## Hint 2

For the attention, start each head's `Q`, `K` and `V` at column `h * d`, and use `D` as the distance between rows. Launch a 2D grid: query tiles in `x`, heads in `y`.

## Hint 3

If the test with one token passes and the one with two fails, look at the mask, the rotation (token 0 is not rotated at all) and the row distance.

## Hint 4

To find a slow part, launch only that part and bench, or profile the whole layer: Nsight Compute lists every kernel with its own time.
