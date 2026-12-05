# Hints for vector add

Each `## Hint` section is revealed one at a time by `gpu-gym hint vector_add`.

## Hint 1

One program per `BLOCK` elements: `offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)` and `mask = offs < N`. `tl.load` both inputs with `mask=mask`, add, and `tl.store` with the same mask. `BLOCK` must be a `tl.constexpr` power of two.

## Hint 2

Write into `C` through the pointer. `C = A + B` in `solve` only rebinds a local name and the test sees the untouched output.

## Hint 3

This kernel is memory-bound. Compare the benchmark's GB/s with the copy peak before tuning anything, then try a larger `BLOCK` and `num_warps=8` in the launch: `add_kernel[grid](..., BLOCK=4096, num_warps=8)`.
