# Hints for SAXPY

Each `## Hint` section is revealed one at a time by `gpu-gym hint saxpy`.

## Hint 1

One thread per element with a bounds check, as in vector add, then `C[i] = alpha * A[i] + B[i];`. The compiler turns this into a single fused multiply-add (`fmaf`). Keep the math in float: write `2.0f`, not `2.0`, if you add any constants.

## Hint 2

Count the bytes. Two kernels, one for `C = alpha * A` and one for `C += B`, are correct but make two passes: the first reads `A` and writes `C` (8 bytes per element), the second reads `C` and `B` and writes `C` (12 bytes). One fused kernel moves 12 bytes per element in total. This is why every framework fuses elementwise chains.

## Hint 3

The remaining gains come from moving memory efficiently. Use a grid-stride loop with a fixed number of blocks, and load `A` and `B` as `float4`. Handle the last `N % 4` elements separately. Mark the pointers `__restrict__`.

## Hint 4

Have each thread issue all of its loads before it does any math, for example two `float4` from `A` and two from `B` per loop iteration. More independent loads in flight hide memory latency better.
