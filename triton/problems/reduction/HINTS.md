# Hints for sum reduction

Each `## Hint` section is revealed one at a time by `gpu-gym hint reduction`.

## Hint 1

Triton: call `out.zero_()` in `solve`, sum the masked block with `tl.sum(x, axis=0)` (use `other=0.0` in the load), and `tl.atomic_add(out, total)`. That is already one atomic per block.

## Hint 2

Floating-point addition is not associative, so the order of atomics changes the last bits. The tolerance allows it.

## Hint 3

Fewer, larger programs: loop over several blocks inside one program and keep a running vector sum before the final `tl.sum`.
