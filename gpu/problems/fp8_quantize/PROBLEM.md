# Quantize to FP8

**Level:** medium   **Teaches:** the E4M3 format, rounding by hand, saturation, wide loads and stores

**Course:** read [Tensor Cores and modern GPUs](#/gym/cuda/architectures_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Turn each 32-bit float into an 8-bit float. Multiply `X[i]` by `scale`, find the FP8 number closest to the result, and store its 8 bits in `Y[i]`.

Large models are trained and served in FP8, because the numbers take half the space of FP16 and newer GPUs multiply them twice as fast. FP8 has very few values, at most 448 in size, so the data is first scaled to fit. This kernel is the step before every FP8 matmul.

There is no FP8 type in CUDA C++ that you need here. You build the 8 bits yourself, and that works on any GPU.

## Example

With `scale = 1`:

| `X` | nearest FP8 value | bits (sign, exponent, fraction) | `Y` |
| --- | --- | --- | --- |
| 1.0 | 1.0 | `0 0111 000` | 56 |
| -1.5 | -1.5 | `1 0111 100` | 188 |
| 1.0625 | 1.0 (halfway to 1.125, so take the even one) | `0 0111 000` | 56 |
| 300 | 288 | `0 1111 001` | 121 |
| 1000 | 448 (the largest) | `0 1111 110` | 126 |
| 0.005 | 0.005859375 | `0 0000 011` | 3 |

## Arguments

| Name    | Type           | Shape | Role   |
| ------- | -------------- | ----- | ------ |
| `X`     | `const float*` | `N`   | input  |
| `scale` | `float`        |       | scalar |
| `Y`     | `uint8_t*`     | `N`   | output |
| `N`     | `int`          |       | size   |

There are no NaNs or infinities in `X`. The result must match bit for bit.

## Formula

The format is **E4M3**: 1 sign bit, 4 exponent bits `e`, 3 fraction bits `f`.

```
e from 1 to 15:   value = 2^(e - 7) * (1 + f / 8)
e = 0:            value = 2^(-6) * (f / 8) = f / 512
e = 15 and f = 7 is NaN, so the largest value is 2^8 * (1 + 6/8) = 448

v    = X[i] * scale
Y[i] = bits of the E4M3 number nearest to v
         halfway cases: the one whose last fraction bit is 0
         |v| above 448: 448 with the sign of v
         the sign bit is kept, also when the result is 0
```

## How to think about it

An FP32 number has the same three parts, only wider: 8 exponent bits and 23 fraction bits. So for ordinary values the work is on integers:

- Keep the top 3 of the 23 fraction bits, which means dropping the last 20 bits, **with rounding**.
- Change the exponent bias from 127 to 7.

Rounding can carry: 1.97 rounds up to 2.0, so the fraction becomes 0 and the exponent grows by one. If you add to the bits as one integer, the carry moves into the exponent by itself.

Two ranges need their own rule. Values from 448 up stay at 448. Values below `2^-6` have no leading 1 in FP8, and there the numbers are simply multiples of `1/512`.

One of the tests contains every FP8 value, every point halfway between two of them, and the floats just beside those points.

The benchmark reads 4 bytes and writes 1 byte per element, so it should end up near your GPU's memory bandwidth.

## In an interview

Number formats come up in most questions about modern training. People want to see that you know what a format can represent, and what happens at its edges.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why round to even and not always up at a halfway point?
- How do you choose `scale`, and what goes wrong if it is too large or too small?
- When would you use E5M2, the other FP8 format?
