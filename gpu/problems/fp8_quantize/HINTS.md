# Hints for fp8_quantize

Each `## Hint` section is revealed one at a time by `gpu-gym hint fp8_quantize`.

## Hint 1

Get the bits of a float with `__float_as_uint(v)`. Take the sign out first and work on `fabsf(v)`. The FP8 sign bit is bit 7.

## Hint 2

For the small range, `rintf(a * 512.0f)` is the whole answer: it rounds halfway cases to even. If it gives 8, that is `0 0001 000`, which is exactly `2^-6`. You do not need a special case.

## Hint 3

To round away the last 20 bits with ties to even, add `0x7FFFF`, and add 1 more if bit 20 is already 1. Then shift right by 20. The result is the exponent and the 3 fraction bits in one integer, still with bias 127. Subtract `(127 - 7) << 3`.

## Hint 4

When it passes, read four floats with one `float4` load and write four bytes with one `uchar4` store. Handle the last `N % 4` elements on their own.
