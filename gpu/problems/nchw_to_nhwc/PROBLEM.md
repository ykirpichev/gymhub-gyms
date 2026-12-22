# Channels last

**Level:** medium   **Teaches:** strided access in two directions, shared-memory staging, choosing a tile for the shape

**Course:** read [The memory hierarchy](#/gym/cuda/memory_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

A colour image can be stored in two ways. **NCHW** keeps each channel as its own plane: all the red values, then all the green, then all the blue. **NHWC** keeps each pixel together: red, green, blue of pixel 0, then of pixel 1, and so on.

`X` is a batch of `N` images in NCHW order. Write the same values to `Y` in NHWC order. No number changes, only its place. PyTorch does this when a model switches to the `channels_last` format: `X.permute(0, 2, 3, 1).contiguous()`.

## Example

```
N = 1, C = 3, H = 2, W = 2     one image, 3 channels, 4 pixels

three planes of four pixels:
X = [ 1 2 3 4 | 5 6 7 8 | 9 10 11 12 ]

four pixels of three channels:
Y = [ 1 5 9 | 2 6 10 | 3 7 11 | 4 8 12 ]
```

Follow the 6. It is channel 1, row 0, column 1. In `X` it is the second value of the second plane, `X[5]`. In `Y` it is the middle value of the second pixel, `Y[4]`.

## Arguments

| Name | Type           | Shape           | Role   |
| ---- | -------------- | --------------- | ------ |
| `X`  | `const float*` | `N × C × H × W` | input  |
| `Y`  | `float*`       | `N × H × W × C` | output |
| `N`  | `int`          |                 | size   |
| `C`  | `int`          |                 | size   |
| `H`  | `int`          |                 | size   |
| `W`  | `int`          |                 | size   |

Both are flat, row-major arrays. `C` ranges from 1 to 1024, and `H × W` from 1 to about 50,000. None of the sizes needs to be a multiple of anything.

## Formula

```
Y[((n * H + h) * W + w) * C + c] = X[((n * C + c) * H + h) * W + w]
```

## How to think about it

Fix one image. With `P = H × W` pixels, the input is a `C × P` matrix (one row per channel) and the output is the `P × C` matrix: **this is a transpose of a rectangular matrix**, once per image. The `transpose` exercise in the next track is the square version of the same idea. Here there is one extra difficulty: the two sides can be extremely unequal. An RGB image has `C = 3` and `P = 50,176`; the last stage of a ResNet has `C = 1024` and `P = 49`.

One thread per output element is correct and slow. Consecutive threads write consecutive addresses of `Y` (coalesced), but they read addresses of `X` that are `P` floats apart: every lane of a warp touches its own 32-byte sector, so the kernel moves 8 times the bytes it needs on the read side.

The fix is to let a block read a tile of the `C × P` matrix **along its rows** into shared memory, and write it out **along the rows of the output**. Now both global accesses are coalesced, and the strided access happens in shared memory, where it only costs if it causes bank conflicts.

Think about the tile shape before you code. A 32 × 32 tile is fine when both `C` and `P` are large. When `C` is 3 or 4, a tile of `C × 256` pixels fills the block's warps better. When `C` is small you can even skip shared memory: a thread that owns one pixel reads its `C` values (each load of the warp is coalesced, because neighbouring threads own neighbouring pixels) and writes them next to each other.

## Targets

`gpu-gym bench nchw_to_nhwc` prints your memory rate as a share of this GPU's copy peak, and the time of the PyTorch reference.

| Tier | Target |
| ---- | ------ |
| Bronze | Correct on every case |
| Silver | At most 1.5 times the time of the PyTorch reference on the benchmark shape (`32 × 256 × 56 × 56`) |
| Gold | As fast as the PyTorch reference, or faster. Then aim for 70% of the copy peak |

## In an interview

Layout conversion is a favourite "simple kernel, where is the time going?" question.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why is the naive kernel slow on the read side but not on the write side? What if you index threads by input element instead?
- How does the best tile shape change between `C = 3` and `C = 1024`?
- Where do bank conflicts appear in your shared-memory tile, and how did you remove them?
