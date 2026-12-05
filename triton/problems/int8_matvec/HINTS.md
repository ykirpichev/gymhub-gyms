# Hints for int8 weight matvec

Each `## Hint` section is revealed one at a time by `gpu-gym hint int8_matvec`.

## Hint 1

In Triton: one program per block of rows, load `W` blocks with `tl.load(...).to(tl.float32)`, `x` blocks with `.to(tl.float32)`, accumulate `tl.sum(w * x[None, :], axis=1)` over `K`, then multiply by the scales.

## Hint 2

`W` is `N × K` row-major. A tile is `rows[:, None] * K + cols[None, :]`, masked on both.

## Hint 3

The floor is reading `W` once: `N K` bytes. Measure against it.
