# RMSNorm

**Level:** medium   **Teaches:** one block per row, warp shuffles, keeping a row in registers

**Course:** read [Performance and profiling](#/gym/cuda/performance_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Bring every row of `X` to the same size. For each row, square all values, take their mean and then the square root: that is the row's root mean square, its typical size. Divide the row by it, then multiply column `c` by a learned `weight[c]`.

This is the normalization in Llama, Mistral, Qwen and most recent language models. It is layer norm without the mean and without the bias, so there is less to compute.

## Example

```
X      = [[1, 2, 3, 4]]     weight = [1, 1, 2, 0.5]     eps = 1e-6

1. mean of the squares    (1 + 4 + 9 + 16) / 4 = 7.5
2. one over the root      1 / sqrt(7.5) = 0.36515
3. scale the row          [0.36515, 0.73030, 1.09545, 1.46059]
4. times weight           [0.36515, 0.73030, 2.19089, 0.73030]  = Y
```

## Arguments

| Name     | Type           | Shape         | Role   |
| -------- | -------------- | ------------- | ------ |
| `X`      | `const float*` | `rows × cols` | input  |
| `weight` | `const float*` | `cols`        | input  |
| `Y`      | `float*`       | `rows × cols` | output |
| `rows`   | `int`          |               | size   |
| `cols`   | `int`          |               | size   |
| `eps`    | `float`        |               | scalar |

Row-major: element `(r, c)` is at `X[r * cols + c]`.

## Formula

For each row `r`:

```
ms      = (1 / cols) * sum over c of X[r, c]^2
Y[r, c] = X[r, c] / sqrt(ms + eps) * weight[c]
```

## How to think about it

Each row needs one number, the sum of its squares, before any output can be written. So the kernel is a reduction followed by an elementwise pass, like `row_softmax` and `layer_norm`, but with a single reduction instead of two.

That makes RMSNorm a good place to get the reduction really fast. The work is one multiply-add per element, so the kernel is memory-bound: the ideal is to read `X` once and write `Y` once. A simple version reads `X` twice, once to reduce and once to scale. To avoid the second read, keep the row in registers between the two steps.

If you did `layer_norm` already, start from it and delete what you do not need.

## In an interview

A memory-bound row reduction that appears in every LLM layer; interviewers look for one read of `X`.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- What is the lower bound on time for an 8192 × 4096 FP32 input at 3 TB/s?
- How would you keep the row in registers between the reduction and the scale?
- Fuse the residual add with the norm (`x = x + residual; y = rmsnorm(x)`). What do you write back?

## This version and the other one

This is the kernel version: one row per block in CUDA, benchmarked against memory bandwidth. The LLM gym's `rms_norm` is the PyTorch version over batched CUDA tensors, where the point is the formula and its broadcasting.
