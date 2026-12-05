# Hints for SAXPY

Each `## Hint` section is revealed one at a time by `gpu-gym hint saxpy`.

## Hint 1

`alpha` is already passed into the kernel. Load `a` and `b` with the mask, compute `alpha * a + b`, and store.

## Hint 2

Do not split the work into two launches: the second one reads `C` back from memory.

## Hint 3

In Triton, try a larger `BLOCK` and `num_warps=8`.
