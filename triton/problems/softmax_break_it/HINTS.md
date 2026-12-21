# Hints for finding a masked softmax counterexample

Each `## Hint` section is revealed one at a time.

## Hint 1

Padding exists only when `cols` is not a power of two. With `cols = 8` or `512` every lane is real, so no input of
that width can break this kernel.

## Hint 2

The padding loads as 0. It becomes the row's maximum when every real value is below 0. Then the kernel computes
`exp(x - 0)` instead of `exp(x - max)`. Mathematically that is the same softmax. In float32, is it?

## Hint 3

`exp(-1000)` is 0 in float32. If every term of the sum underflows, the kernel divides 0 by 0.
