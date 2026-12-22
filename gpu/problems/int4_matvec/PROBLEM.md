# Int4 weights: matrix-vector product

**Level:** hard   **Teaches:** unpacking 4-bit weights, group scales, loads that match the group size

**Course:** read [Tensor Cores and modern GPUs](#/gym/cuda/architectures_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Multiply a matrix by a vector, with **two weights in every byte**. Each weight is a number from 0 to 15, and 8 stands for zero. One scale for each group of 32 neighbouring weights turns the numbers back into real weights.

This is how large language models run on small machines: the weights take an eighth of the space of FP32, and the scale per group keeps the error small. Do `int8_matvec` first. New here are the unpacking, and a scale that changes within a row.

## Example

One row of 64 weights, so two groups. All of `x` is 1. Only three weights are not zero:

```
byte 0 of the row  = 0x9A     low 4 bits first:
    weight 0 = 10 - 8 =  2        (low  4 bits, 0xA = 10)
    weight 1 =  9 - 8 =  1        (high 4 bits, 0x9 =  9)
last byte          = 0xF0
    weight 62 =  0 - 8 = -8
    weight 63 = 15 - 8 =  7
every other byte   = 0x88     two zeros

scale = [0.5, 0.1]

group 0 (weights  0 to 31):  ( 2 + 1) * 0.5 =  1.5
group 1 (weights 32 to 63):  (-8 + 7) * 0.1 = -0.1
y[0] = 1.4
```

## Arguments

| Name    | Type             | Shape      | Role   |
| ------- | ---------------- | ---------- | ------ |
| `W`     | `const uint8_t*` | `M × N/2`  | input  |
| `scale` | `const float*`   | `M × N/32` | input  |
| `x`     | `const float*`   | `N`        | input  |
| `y`     | `float*`         | `M`        | output |
| `M`     | `int`            |            | size   |
| `N`     | `int`            |            | size   |

`N` is a multiple of 32. Weight `(m, n)` is in byte `W[m * (N / 2) + n / 2]`: the low 4 bits if `n` is even, the high 4 bits if `n` is odd.

## Formula

```
w(m, n) = (4-bit number) - 8
y[m]    = sum over groups g of  scale[m, g] * (sum over n in group g of w(m, n) * x[n])
```

## How to think about it

Start with one warp per row, as in `int8_matvec`, and one weight per lane. Two neighbouring lanes then load the same byte, and every weight needs its scale.

A lane can take more. Eight weights fit in one 32-bit load, and a whole group of 32 in one 16-byte load. The lane unpacks them in registers and multiplies their sum by the scale once.

More weights per lane means fewer loads of `W`. But what happens to the loads of `x`? Write down which addresses of `x` the 32 lanes read at the same moment, for one weight, for 8 and for 32 weights per lane. Then bench more than one version.

The weights take `M * N / 2` bytes. The scales add a quarter of that, so they are not free. `x` is small and stays in the cache.

Reading is only half the story here. Every weight needs a shift, a mask, a subtraction, a conversion and a multiply-add. After the bench, look at the share of the copy peak: is your kernel close to the limit of the memory, or is it waiting for something else?

## In an interview

Weight formats for inference come up often, and the question behind them is always the same: how many bytes are read for one token, and what does the unpacking cost?

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- How many bits per weight does this format really use? What would groups of 128 change?
- Is your kernel limited by memory or by arithmetic? How can you tell from the bench?
- Why do these formats have one scale per group and not one per matrix?
