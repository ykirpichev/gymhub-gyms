# 2D convolution

**Level:** medium   **Teaches:** 2D thread indexing, shared-memory tiles with halos, constant memory

**Course:** read [Shared memory and tiling](#/gym/cuda/shared_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Slide a small filter over an image. At every position, multiply each filter value with the pixel under it, and add up the products. Blurs, edge detectors and the layers of a convolutional network all work this way.

`A` is the `H × W` image and `F` the `KH × KW` filter. Use only positions where the filter lies fully inside the image (no padding, stride 1), so `C` is a little smaller than `A`. The filter is not flipped, the same as in PyTorch's `conv2d`.

## Example

```
A = [[1, 2, 3],        F = [[1, 2],
     [4, 5, 6],             [3, 4]]
     [7, 8, 9]]

filter at the top left:      1*1 + 2*2 + 4*3 + 5*4 = 37      C[0, 0]
one step to the right:       2*1 + 3*2 + 5*3 + 6*4 = 47      C[0, 1]
one step down:               4*1 + 5*2 + 7*3 + 8*4 = 67      C[1, 0]

C = [[37, 47],
     [67, 77]]
```

The 5 in the middle is used at all four positions.

## Arguments

| Name | Type           | Shape                         | Role   |
| ---- | -------------- | ----------------------------- | ------ |
| `A`  | `const float*` | `H × W`                       | input  |
| `F`  | `const float*` | `KH × KW`                     | input  |
| `C`  | `float*`       | `(H - KH + 1) × (W - KW + 1)` | output |
| `H`  | `int`          |                               | size   |
| `W`  | `int`          |                               | size   |
| `KH` | `int`          |                               | size   |
| `KW` | `int`          |                               | size   |

All three are row-major. `A[i, j]` is at `A[i * W + j]`. `C` has `OW = W - KW + 1` columns, so `C[i, j]` is at `C[i * OW + j]`. The filter is at most 15 × 15 and always fits inside the image.

## Formula

```
C[i, j] = sum over u in [0, KH), v in [0, KW) of A[i + u, j + v] * F[u, v]
```

## How to think about it

Each output is independent, so one thread per output is the natural split. Use a 2D grid: `blockIdx.y` and `threadIdx.y` pick the row, `blockIdx.x` and `threadIdx.x` pick the column. Put `x` on columns so neighbouring threads read neighbouring addresses.

Each input pixel is read by up to `KH * KW` different threads. The cache catches much of that. There are two ways to help it. A thread can write several neighbouring outputs and keep the inputs they share in registers. Or a block can load its tile of `A` into shared memory once. A block that writes a `16 × 16` patch of `C` needs a `(16 + KH - 1) × (16 + KW - 1)` patch of `A`: the tile plus a border, called the halo. Bench both ways: only one of them reduces the number of loads.

Every thread reads the same filter value at the same time. Constant memory is built for exactly that: one read, broadcast to the whole warp.

## In an interview

A tiling question in two dimensions; often turned into 'how would you do this with a matmul' (im2col).

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Sketch the shared-memory tile with its halo for a 3×3 filter and a 16×16 block.
- What is im2col, and what does it cost in memory? When do libraries use implicit GEMM instead?
- Why do GPU convolution libraries prefer channels-last (NHWC) layouts?
